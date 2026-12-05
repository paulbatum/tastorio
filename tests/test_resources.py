import io
import json
import zipfile
from unittest.mock import patch

from tests.support import WorkspaceTest
from tools import common
from tools import resources

CHECKSUMS = f"{'d' * 64}  factorio-headless_linux_2.1.26.tar.xz\n{'e' * 64}  factorio_linux_2.1.26.tar.xz\n"


def api_archive(version: str, extra: dict | None = None) -> bytes:
    documents = {
        "runtime-api.json": {
            "application_version": version,
            "stage": "runtime",
            "classes": [{"name": "LuaEntity", "methods": [{"name": "teleport"}], "attributes": [{"name": "health"}]}],
            "events": [{"name": "on_tick"}],
            "concepts": [{"name": "MapPosition"}],
            "global_objects": [{"name": "game", "type": "LuaGameScript"}],
            "global_functions": [{"name": "log"}],
            "defines": [{"name": "riding", "subkeys": [{"name": "direction", "values": [{"name": "left"}]}]}],
        },
        "prototype-api.json": {
            "application_version": version,
            "stage": "prototype",
            "prototypes": [
                {"name": "EntityPrototype", "properties": [{"name": "max_health"}]},
                {"name": "AccumulatorPrototype", "typename": "accumulator", "properties": []},
            ],
            "types": [{"name": "Color", "properties": [{"name": "r"}]}, {"name": "FileName"}, {"name": "Hidden", "inline": True}],
        },
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, document in documents.items():
            archive.writestr(f"files/{name}", json.dumps(document | (extra or {})))
    return buffer.getvalue()


class LockTests(WorkspaceTest):
    def test_rejects_malformed_lock(self):
        for field, value in (("schema", 2), ("factorio_version", "latest"), ("sources", {})):
            self.lock[field] = value
            self.write_lock()
            with self.assertRaises(common.ToolError):
                common.load_lock()

    def test_locked_bytes_caches_only_matching_content(self):
        digest = common.sha256(b"right")
        with self.assertRaisesRegex(common.ToolError, "not cached"):
            common.locked_bytes(digest, "thing")
        with self.assertRaisesRegex(common.ToolError, "does not match"):
            common.locked_bytes(digest, "thing", lambda: b"wrong")
        self.assertFalse((common.CACHE / digest).exists())
        self.assertEqual(common.locked_bytes(digest, "thing", lambda: b"right"), b"right")
        self.assertEqual(common.locked_bytes(digest, "thing"), b"right")
        (common.CACHE / digest).write_bytes(b"tampered")
        with self.assertRaisesRegex(common.ToolError, "corrupt"):
            common.locked_bytes(digest, "thing")

    def test_lock_version_resolves_checksums_from_scratch(self):
        common.LOCK.unlink()
        api = api_archive("2.1.26")
        with patch.object(common, "fetch", side_effect=[CHECKSUMS.encode(), api]):
            resources.lock_version("2.1.26")
        lock = common.load_lock()
        self.assertEqual(lock["factorio_version"], "2.1.26")
        self.assertEqual(lock["sources"]["headless"], {"url": "https://www.factorio.com/get-download/2.1.26/headless/linux64", "sha256": "d" * 64})
        self.assertEqual(lock["sources"]["api"], {"url": "https://lua-api.factorio.com/2.1.26/static/archive.zip", "sha256": common.sha256(api)})

    def test_lock_version_leaves_lock_alone_on_failure(self):
        before = common.LOCK.read_bytes()
        cases = {
            "no headless checksum": [CHECKSUMS.replace("2.1.26", "2.1.27").encode(), api_archive("2.1.26")],
            "does not describe": [CHECKSUMS.encode(), api_archive("2.1.25")],
        }
        for message, responses in cases.items():
            with patch.object(common, "fetch", side_effect=responses), self.assertRaisesRegex(common.ToolError, message):
                resources.lock_version("2.1.26")
            self.assertEqual(common.LOCK.read_bytes(), before)
        with self.assertRaisesRegex(common.ToolError, "exact"):
            resources.lock_version("latest")


class InstallTests(WorkspaceTest):
    def lock_api(self, archive: bytes):
        self.lock["sources"]["api"]["sha256"] = common.sha256(archive)
        self.write_lock()

    def test_sync_api_installs_stamped_extract(self):
        archive = api_archive("2.1.25")
        self.lock_api(archive)
        with patch.object(common, "fetch", return_value=archive):
            resources.sync("api")
        installed = common.RESOURCES / "2.1.25/api"
        self.assertEqual((installed / resources.STAMP).read_text().strip(), common.sha256(archive))
        self.assertTrue((installed / "files/runtime-api.json").is_file())

    def test_wrong_version_archive_keeps_previous_install(self):
        previous = common.RESOURCES / "2.1.25/api/keep"
        previous.parent.mkdir(parents=True)
        previous.write_text("previous")
        archive = api_archive("2.1.24")
        self.lock_api(archive)
        with patch.object(common, "fetch", return_value=archive), self.assertRaisesRegex(common.ToolError, "does not describe"):
            resources.sync("api")
        self.assertEqual(previous.read_text(), "previous")
        self.assertEqual([path.name for path in previous.parent.parent.iterdir()], ["api"])

    def test_verify_requires_install_from_locked_archive(self):
        archive = api_archive("2.1.25")
        self.lock_api(archive)
        with patch.object(common, "fetch", return_value=archive):
            resources.sync("api")
        self.lock["sources"]["api"]["sha256"] = "b" * 64
        self.write_lock()
        with self.assertRaisesRegex(common.ToolError, "api is not installed from the locked archive"):
            resources.verify()


class DumpAndIndexTests(WorkspaceTest):
    def write_dump(self, profile: str, data_raw: dict):
        directory = resources.dump_dir(self.lock, profile)
        output = directory / "write-data/script-output/data-raw-dump.json"
        output.parent.mkdir(parents=True)
        output.write_text(json.dumps(data_raw))
        (directory / "provenance.json").write_text(json.dumps(resources.provenance(self.lock, profile)))

    def test_base_profile_disables_bundled_expansions(self):
        enabled = {mod["name"]: mod["enabled"] for mod in resources.mod_list("base")["mods"]}
        self.assertEqual(enabled, {"base": True, "quality": False, "elevated-rails": False, "space-age": False})
        self.assertTrue(all(mod["enabled"] for mod in resources.mod_list("space-age")["mods"]))

    def test_dump_from_another_lock_is_rejected(self):
        self.write_dump("base", {})
        resources.check_dump(self.lock, "base")
        self.lock["sources"]["headless"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(common.ToolError, "not generated from the current lock"):
            resources.check_dump(self.lock, "base")

    def test_api_symbols_locate_members_and_data_raw_keys(self):
        with zipfile.ZipFile(io.BytesIO(api_archive("2.1.25"))) as archive:
            rows = {row["name"]: row for row in resources.api_symbols(lambda name: archive.read(f"files/{name}"))}
        self.assertEqual(rows["LuaEntity.teleport"], {"stage": "runtime", "kind": "method", "name": "LuaEntity.teleport", "doc": "classes/LuaEntity.html#teleport"})
        self.assertEqual(rows["on_tick"]["doc"], "events.html#on_tick")
        self.assertEqual(rows["defines.riding.direction.left"]["doc"], "defines.html#defines.riding.direction.left")
        self.assertEqual(rows["game"]["doc"], "classes/LuaGameScript.html")
        self.assertEqual(rows["AccumulatorPrototype"]["typename"], "accumulator")
        self.assertNotIn("typename", rows["EntityPrototype"])
        self.assertEqual(rows["Color.r"]["doc"], "types/Color.html#r")
        self.assertNotIn("Hidden", rows)
        self.assertEqual(list(rows), sorted(rows))

    def test_index_writes_api_and_prototype_locators(self):
        archive = api_archive("2.1.25")
        self.lock["sources"]["api"]["sha256"] = common.sha256(archive)
        self.write_lock()
        with patch.object(common, "fetch", return_value=archive):
            resources.sync("api")
        self.write_dump("base", {"recipe": {"iron-plate": {}, "copper-plate": {}}, "item": {"wood": {}}})
        resources.index()
        indexes = common.RESOURCES / "2.1.25/indexes"
        self.assertIn('"name":"LuaEntity.health"', (indexes / "api-symbols.jsonl").read_text())
        self.assertEqual(
            [json.loads(line) for line in (indexes / "prototypes-base.jsonl").read_text().splitlines()],
            [{"type": "item", "name": "wood"}, {"type": "recipe", "name": "copper-plate"}, {"type": "recipe", "name": "iron-plate"}],
        )
        self.assertFalse((indexes / "prototypes-space-age.jsonl").exists())
