//! Acquire, verify, and index the version-locked Factorio resources.
//!
//! `resources.lock.json` pins an exact Factorio version plus the URL and sha256 of its Lua API archive and its Linux
//! headless build. `sync` downloads both (through a content-addressed cache in `.cache/downloads/`) and extracts them
//! under `resources/<version>/`; `verify` checks an install offline; `lock` re-pins to another version; `dump` runs
//! the headless build to write `data.raw` for a mod profile; `index` writes JSONL locator indexes for the API and any
//! dumps. Downloads use `curl` and the headless archive is unpacked with `tar`.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::headless::write_atomic;
use crate::prototypes::repo_root;

/// The API documents in the archive's `files/` directory and the `stage` each must declare.
pub const API_DOCUMENTS: [(&str, &str); 2] = [("runtime-api.json", "runtime"), ("prototype-api.json", "prototype")];
/// Mods shipped with the game.
pub const BUNDLED_MODS: [&str; 4] = ["base", "quality", "elevated-rails", "space-age"];
/// Dump profiles and the mods each enables.
pub const PROFILES: [(&str, &[&str]); 2] = [("base", &["base"]), ("space-age", &BUNDLED_MODS)];
pub const CHECKSUMS_URL: &str = "https://www.factorio.com/download/sha256sums/";
/// File written into an installed directory recording the sha256 of the archive it came from.
pub const STAMP: &str = ".archive-sha256";
pub const KINDS: [&str; 2] = ["api", "headless"];
const USER_AGENT: &str = "tastorio-resource-tool/1";

// ---------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------

pub fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn is_version(text: &str) -> bool {
    let parts: Vec<&str> = text.split('.').collect();
    parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

pub fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// `value` with every object's keys sorted (recursively).
pub fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(keys.into_iter().map(|k| (k.clone(), sort_keys(&map[k]))).collect())
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// One compact JSON line with sorted keys.
pub fn json_line(value: &Value) -> String {
    sort_keys(value).to_string() + "\n"
}

/// Download `url` into memory with `curl`.
pub fn fetch(url: &str) -> Result<Vec<u8>> {
    let output = Command::new("curl")
        .args(["--fail", "--silent", "--show-error", "--location", "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "180", "--user-agent", USER_AGENT, url])
        .stdin(Stdio::null())
        .output()
        .context("cannot run curl")?;
    if !output.status.success() {
        bail!("download failed ({url}): {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    Ok(output.stdout)
}

// ---------------------------------------------------------------------------------------------------------------
// The repository's resource layout
// ---------------------------------------------------------------------------------------------------------------

/// A parsed, validated `resources.lock.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Lock {
    /// The full document, so unknown fields survive a re-lock.
    pub document: Value,
    pub version: String,
}

impl Lock {
    pub fn parse(text: &str) -> Result<Self> {
        let document: Value = serde_json::from_str(text).context("cannot parse resources.lock.json")?;
        ensure!(document["schema"] == json!(1), "malformed resources.lock.json: unsupported schema");
        let version = document["factorio_version"].as_str().unwrap_or_default().to_string();
        ensure!(is_version(&version), "malformed resources.lock.json: bad factorio_version {version:?}");
        for kind in KINDS {
            let source = &document["sources"][kind];
            let url_ok = source["url"].as_str().is_some_and(|u| u.starts_with("https://"));
            let digest_ok = source["sha256"].as_str().is_some_and(is_digest);
            ensure!(url_ok && digest_ok, "malformed resources.lock.json: bad {kind} source");
        }
        Ok(Self { document, version })
    }

    pub fn url(&self, kind: &str) -> &str {
        self.document["sources"][kind]["url"].as_str().unwrap_or_default()
    }

    pub fn sha256(&self, kind: &str) -> &str {
        self.document["sources"][kind]["sha256"].as_str().unwrap_or_default()
    }
}

/// Paths of the resource tree rooted at a repository.
#[derive(Debug, Clone)]
pub struct Resources {
    pub root: PathBuf,
}

impl Default for Resources {
    fn default() -> Self {
        Self::new(repo_root())
    }
}

impl Resources {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn lock_path(&self) -> PathBuf {
        self.root.join("resources.lock.json")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.root.join(".cache/downloads")
    }

    pub fn load_lock(&self) -> Result<Lock> {
        let path = self.lock_path();
        let text = fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
        Lock::parse(&text)
    }

    pub fn write_lock(&self, document: &Value) -> Result<()> {
        write_atomic(&self.lock_path(), serde_json::to_string_pretty(&sort_keys(document))? + "\n")
    }

    pub fn version_dir(&self, lock: &Lock) -> PathBuf {
        self.root.join("resources").join(&lock.version)
    }

    pub fn executable(&self, lock: &Lock) -> PathBuf {
        self.version_dir(lock).join("headless/factorio/bin/x64/factorio")
    }

    pub fn api_files(&self, lock: &Lock) -> PathBuf {
        self.version_dir(lock).join("api/files")
    }

    pub fn dump_dir(&self, lock: &Lock, profile: &str) -> PathBuf {
        self.version_dir(lock).join("derived").join(profile)
    }

    /// The content pinned by `digest` from the download cache, or from `produce` on a miss. Without `produce` the
    /// lookup is offline. Content that does not match is never cached.
    pub fn locked_bytes(
        &self,
        digest: &str,
        label: &str,
        produce: Option<&dyn Fn() -> Result<Vec<u8>>>,
    ) -> Result<Vec<u8>> {
        let path = self.cache_dir().join(digest);
        if path.is_file() {
            let data = fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
            ensure!(sha256_hex(&data) == digest, "cached {label} is corrupt; delete {} and sync again", path.display());
            return Ok(data);
        }
        let produce = produce.ok_or_else(|| anyhow!("{label} is not cached; run sync"))?;
        let data = produce()?;
        let actual = sha256_hex(&data);
        ensure!(actual == digest, "{label} does not match the locked sha256 (expected {digest}, got {actual})");
        write_atomic(&path, &data)?;
        Ok(data)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------------------------

/// Check both API documents (read through `read`) describe `version`.
pub fn check_api(read: impl Fn(&str) -> Result<Vec<u8>>, version: &str) -> Result<()> {
    for (filename, stage) in API_DOCUMENTS {
        let document: Value = read(filename)
            .and_then(|bytes| Ok(serde_json::from_slice(&bytes)?))
            .map_err(|e| anyhow!("cannot read {filename}: {e:#}"))?;
        ensure!(
            document["application_version"] == json!(version) && document["stage"] == json!(stage),
            "{filename} does not describe the {stage} API of Factorio {version}"
        );
    }
    Ok(())
}

fn read_file(dir: &Path) -> impl Fn(&str) -> Result<Vec<u8>> + '_ {
    move |name| fs::read(dir.join(name)).with_context(|| format!("cannot read {}", dir.join(name).display()))
}

/// Check `path` runs and reports Factorio `version`.
pub fn check_executable(path: &Path, version: &str) -> Result<()> {
    ensure!(
        cfg!(all(target_os = "linux", target_arch = "x86_64")),
        "the headless build requires Linux x86-64; use `sync --only api` elsewhere"
    );
    let output = Command::new(path).arg("--version").stdin(Stdio::null()).output();
    let prefix = format!("Version: {version} ");
    let ok = output
        .as_ref()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).lines().any(|l| l.starts_with(&prefix)));
    ensure!(ok, "{} is not Factorio {version}", path.display());
    Ok(())
}

pub fn profile_mods(profile: &str) -> Result<&'static [&'static str]> {
    PROFILES
        .iter()
        .find(|(name, _)| *name == profile)
        .map(|(_, mods)| *mods)
        .ok_or_else(|| anyhow!("unknown profile {profile:?}"))
}

pub fn provenance(lock: &Lock, profile: &str) -> Result<Value> {
    Ok(json!({
        "factorio_version": lock.version,
        "headless_sha256": lock.sha256("headless"),
        "mods": profile_mods(profile)?,
    }))
}

pub fn mod_list(profile: &str) -> Result<Value> {
    let enabled = profile_mods(profile)?;
    let mods: Vec<Value> = BUNDLED_MODS.iter().map(|name| json!({"name": name, "enabled": enabled.contains(name)})).collect();
    Ok(json!({ "mods": mods }))
}

/// The `data-raw-dump.json` of `profile`, provided it was generated from the current lock.
pub fn check_dump(resources: &Resources, lock: &Lock, profile: &str) -> Result<PathBuf> {
    let directory = resources.dump_dir(lock, profile);
    let data_raw = directory.join("write-data/script-output/data-raw-dump.json");
    let recorded: Option<Value> =
        fs::read_to_string(directory.join("provenance.json")).ok().and_then(|text| serde_json::from_str(&text).ok());
    ensure!(
        recorded.as_ref() == Some(&provenance(lock, profile)?) && data_raw.is_file(),
        "the {profile} dump is missing or was not generated from the current lock; run dump --profile {profile}"
    );
    Ok(data_raw)
}

// ---------------------------------------------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------------------------------------------

/// A staging directory removed on drop unless it was renamed into place.
struct Stage(PathBuf);

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn extract_tar_xz(data: &[u8], into: &Path) -> Result<()> {
    let mut child = Command::new("tar")
        .args(["-xJf", "-", "--no-same-owner", "--no-same-permissions", "-C"])
        .arg(into)
        .stdin(Stdio::piped())
        .spawn()
        .context("cannot run tar")?;
    let written = child.stdin.take().expect("piped stdin").write_all(data);
    let status = child.wait()?;
    written.context("cannot stream the archive to tar")?;
    ensure!(status.success(), "tar failed to extract the headless archive ({status})");
    Ok(())
}

/// Download (or reuse from cache), extract, check, and install one locked source.
pub fn install(resources: &Resources, lock: &Lock, kind: &str) -> Result<()> {
    let url = lock.url(kind).to_string();
    let fetch_url = move || fetch(&url);
    let data = resources.locked_bytes(lock.sha256(kind), &format!("{kind} archive"), Some(&fetch_url))?;
    let target = resources.version_dir(lock).join(kind);
    let parent = target.parent().expect("version dir");
    fs::create_dir_all(parent)?;
    let stage = Stage(parent.join(format!(".{kind}-{}", std::process::id())));
    let _ = fs::remove_dir_all(&stage.0);
    fs::create_dir_all(&stage.0)?;
    match kind {
        "api" => {
            zip::ZipArchive::new(std::io::Cursor::new(data))?.extract(&stage.0)?;
            check_api(read_file(&stage.0.join("files")), &lock.version)?;
        }
        "headless" => {
            extract_tar_xz(&data, &stage.0)?;
            check_executable(&stage.0.join("factorio/bin/x64/factorio"), &lock.version)?;
        }
        _ => bail!("unknown resource kind {kind:?}"),
    }
    fs::write(stage.0.join(STAMP), format!("{}\n", lock.sha256(kind)))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&stage.0, fs::Permissions::from_mode(0o755))?;
    }
    let _ = fs::remove_dir_all(&target);
    fs::rename(&stage.0, &target).with_context(|| format!("cannot install {}", target.display()))?;
    Ok(())
}

/// Download and extract the locked resources (`only` one kind if given).
pub fn sync(resources: &Resources, only: Option<&str>) -> Result<()> {
    let lock = resources.load_lock()?;
    let kinds: Vec<&str> = only.map_or(KINDS.to_vec(), |k| vec![k]);
    for kind in kinds {
        println!("installing {kind} {}...", lock.version);
        install(resources, &lock, kind)?;
    }
    Ok(())
}

/// Check the installed resources against the lock, offline.
pub fn verify(resources: &Resources) -> Result<()> {
    let lock = resources.load_lock()?;
    for kind in KINDS {
        let stamp = resources.version_dir(&lock).join(kind).join(STAMP);
        let recorded = fs::read_to_string(&stamp).unwrap_or_default();
        ensure!(recorded.trim() == lock.sha256(kind), "{kind} is not installed from the locked archive; run sync");
    }
    check_api(read_file(&resources.api_files(&lock)), &lock.version)?;
    check_executable(&resources.executable(&lock), &lock.version)?;
    for (profile, _) in PROFILES {
        if resources.dump_dir(&lock, profile).exists() {
            check_dump(resources, &lock, profile)?;
        }
    }
    Ok(())
}

/// The sha256 Wube publishes for the `version` headless archive in a `sha256sums` listing.
pub fn find_headless_checksum(checksums: &str, version: &str) -> Option<String> {
    let filename = format!("factorio-headless_linux_{version}.tar.xz");
    checksums.lines().find_map(|line| {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.as_slice() {
            [digest, name] if is_digest(digest) && name.trim_start_matches('*') == filename => Some(digest.to_string()),
            _ => None,
        }
    })
}

/// Re-lock to another exact game version.
pub fn lock_version(resources: &Resources, version: &str) -> Result<()> {
    ensure!(is_version(version), "VERSION must be an exact major.minor.patch release");
    let mut document = if resources.lock_path().is_file() { resources.load_lock()?.document } else { json!({"schema": 1}) };
    let checksums = String::from_utf8_lossy(&fetch(CHECKSUMS_URL)?).into_owned();
    let headless = find_headless_checksum(&checksums, version)
        .ok_or_else(|| anyhow!("Wube publishes no headless checksum for {version}"))?;
    let api_url = format!("https://lua-api.factorio.com/{version}/static/archive.zip");
    let api = fetch(&api_url)?;
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(&api))?;
    let mut documents = Vec::new();
    for (name, _) in API_DOCUMENTS {
        let mut bytes = Vec::new();
        if let Ok(mut file) = archive.by_name(&format!("files/{name}")) {
            std::io::Read::read_to_end(&mut file, &mut bytes)?;
        }
        documents.push((name, bytes));
    }
    check_api(|name| Ok(documents.iter().find(|(n, _)| *n == name).map(|(_, b)| b.clone()).unwrap_or_default()), version)?;
    let api_digest = sha256_hex(&api);
    let produce = || Ok(api.clone());
    resources.locked_bytes(&api_digest, "api archive", Some(&produce))?;
    let object = document.as_object_mut().ok_or_else(|| anyhow!("malformed resources.lock.json"))?;
    object.insert("factorio_version".into(), json!(version));
    object.insert(
        "sources".into(),
        json!({
            "api": {"url": api_url, "sha256": api_digest},
            "headless": {"url": format!("https://www.factorio.com/get-download/{version}/headless/linux64"), "sha256": headless},
        }),
    );
    resources.write_lock(&document)
}

/// Generate `data.raw` and the prototype locale for `profile` with the headless build.
pub fn dump(resources: &Resources, profile: &str) -> Result<()> {
    let lock = resources.load_lock()?;
    let mods = mod_list(profile)?;
    let executable = resources.executable(&lock);
    check_executable(&executable, &lock.version)?;
    let directory = resources.dump_dir(&lock, profile);
    let write_data = directory.join("write-data");
    let _ = fs::remove_dir_all(&directory);
    write_atomic(&write_data.join("mods/mod-list.json"), serde_json::to_string(&mods)?)?;
    let config = write_data.join("config/config.ini");
    let read_data = fs::canonicalize(resources.version_dir(&lock).join("headless/factorio/data"))?;
    let write_data_abs = fs::canonicalize(&write_data)?;
    write_atomic(&config, format!("[path]\nread-data={}\nwrite-data={}\n", read_data.display(), write_data_abs.display()))?;
    for flag in ["--dump-data", "--dump-prototype-locale"] {
        let status = Command::new(&executable)
            .arg("--config")
            .arg(&config)
            .arg("--mod-directory")
            .arg(write_data.join("mods"))
            .arg(flag)
            .current_dir(&directory)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status()
            .context("cannot run factorio")?;
        ensure!(status.success(), "factorio {flag} failed; see {}", write_data.join("factorio-current.log").display());
    }
    write_atomic(&directory.join("provenance.json"), json_line(&provenance(&lock, profile)?))?;
    check_dump(resources, &lock, profile)?;
    Ok(())
}

/// Every documented API symbol: its stage, kind, qualified name, and doc page, sorted by (name, stage, kind).
pub fn api_symbols(runtime: &Value, prototype: &Value) -> Vec<Value> {
    let mut rows: Vec<Value> = Vec::new();
    let mut add = |stage: &str, kind: &str, name: String, doc: String, typename: Option<&str>| {
        let mut row = Map::new();
        row.insert("stage".into(), json!(stage));
        row.insert("kind".into(), json!(kind));
        row.insert("name".into(), json!(name));
        row.insert("doc".into(), json!(doc));
        if let Some(t) = typename {
            row.insert("typename".into(), json!(t));
        }
        rows.push(Value::Object(row));
    };
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let name_of = |v: &Value| v["name"].as_str().unwrap_or_default().to_string();

    fn members(
        add: &mut impl FnMut(&str, &str, String, String, Option<&str>),
        stage: &str,
        owner: &Value,
        page: &str,
        kinds: &[(&str, &str)],
    ) {
        let owner_name = owner["name"].as_str().unwrap_or_default();
        for (key, kind) in kinds {
            for member in owner[*key].as_array().into_iter().flatten() {
                let member_name = member["name"].as_str().unwrap_or_default();
                add(stage, kind, format!("{owner_name}.{member_name}"), format!("{page}#{member_name}"), None);
            }
        }
    }

    fn defines(add: &mut impl FnMut(&str, &str, String, String, Option<&str>), group: &Value, prefix: &str) {
        let name = format!("{prefix}.{}", group["name"].as_str().unwrap_or_default());
        add("runtime", "define", name.clone(), format!("defines.html#{name}"), None);
        for value in group["values"].as_array().into_iter().flatten() {
            let value_name = value["name"].as_str().unwrap_or_default();
            add("runtime", "define", format!("{name}.{value_name}"), format!("defines.html#{name}.{value_name}"), None);
        }
        for subgroup in group["subkeys"].as_array().into_iter().flatten() {
            defines(add, subgroup, &name);
        }
    }

    for item in list(&runtime["classes"]) {
        let page = format!("classes/{}.html", name_of(&item));
        add("runtime", "class", name_of(&item), page.clone(), None);
        members(&mut add, "runtime", &item, &page, &[("methods", "method"), ("attributes", "attribute")]);
    }
    for item in list(&runtime["events"]) {
        add("runtime", "event", name_of(&item), format!("events.html#{}", name_of(&item)), None);
    }
    for item in list(&runtime["concepts"]) {
        add("runtime", "concept", name_of(&item), format!("concepts/{}.html", name_of(&item)), None);
    }
    for item in list(&runtime["global_objects"]) {
        add("runtime", "global_object", name_of(&item), format!("classes/{}.html", item["type"].as_str().unwrap_or_default()), None);
    }
    for item in list(&runtime["global_functions"]) {
        add("runtime", "global_function", name_of(&item), "auxiliary/libraries.html".into(), None);
    }
    for item in list(&runtime["defines"]) {
        defines(&mut add, &item, "defines");
    }
    for item in list(&prototype["prototypes"]) {
        let page = format!("prototypes/{}.html", name_of(&item));
        let typename = item["typename"].as_str().filter(|t| !t.is_empty());
        add("prototype", "prototype", name_of(&item), page.clone(), typename);
        members(&mut add, "prototype", &item, &page, &[("properties", "property")]);
    }
    for item in list(&prototype["types"]) {
        if item["inline"].as_bool().unwrap_or(false) {
            continue;
        }
        let page = format!("types/{}.html", name_of(&item));
        add("prototype", "type", name_of(&item), page.clone(), None);
        members(&mut add, "prototype", &item, &page, &[("properties", "property")]);
    }
    let key = |row: &Value| {
        let s = |k: &str| row[k].as_str().unwrap_or_default().to_string();
        (s("name"), s("stage"), s("kind"))
    };
    rows.sort_by_cached_key(key);
    rows
}

/// `{"type", "name"}` for every prototype in a `data-raw-dump.json`, sorted.
pub fn prototype_rows(data_raw: &Value) -> Vec<Value> {
    let mut rows: Vec<(&str, &str)> = data_raw
        .as_object()
        .into_iter()
        .flatten()
        .flat_map(|(kind, prototypes)| prototypes.as_object().into_iter().flatten().map(move |(name, _)| (kind.as_str(), name.as_str())))
        .collect();
    rows.sort_unstable();
    rows.into_iter().map(|(kind, name)| json!({"type": kind, "name": name})).collect()
}

fn read_json(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("cannot parse {}", path.display()))
}

/// Write locator indexes for the API and any generated dumps.
pub fn index(resources: &Resources) -> Result<()> {
    let lock = resources.load_lock()?;
    let api = resources.api_files(&lock);
    check_api(read_file(&api), &lock.version)?;
    let out = resources.version_dir(&lock).join("indexes");
    let rows = api_symbols(&read_json(&api.join("runtime-api.json"))?, &read_json(&api.join("prototype-api.json"))?);
    write_atomic(&out.join("api-symbols.jsonl"), rows.iter().map(json_line).collect::<String>())?;
    for (profile, _) in PROFILES {
        if !resources.dump_dir(&lock, profile).exists() {
            continue;
        }
        let data_raw = read_json(&check_dump(resources, &lock, profile)?)?;
        let lines: String = prototype_rows(&data_raw).iter().map(json_line).collect();
        write_atomic(&out.join(format!("prototypes-{profile}.jsonl")), lines)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tastorio-resources-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_and_json_line() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(json_line(&json!({"b": 1, "a": {"d": "é", "c": [2]}})), "{\"a\":{\"c\":[2],\"d\":\"é\"},\"b\":1}\n");
    }

    #[test]
    fn repository_lock_is_valid() {
        let resources = Resources::default();
        let lock = resources.load_lock().unwrap();
        assert!(is_version(&lock.version));
        for kind in KINDS {
            assert!(lock.url(kind).starts_with("https://") && is_digest(lock.sha256(kind)));
        }
        // The lock file is written with sorted keys and two-space indentation.
        let text = fs::read_to_string(resources.lock_path()).unwrap();
        assert_eq!(serde_json::to_string_pretty(&sort_keys(&lock.document)).unwrap() + "\n", text);
    }

    #[test]
    fn lock_validation() {
        let good = r#"{"schema":1,"factorio_version":"2.1.25","sources":{
            "api":{"url":"https://a","sha256":"ee2dc3e9d6d3ae9670b5227e5369f2a608e62ecaf64bacd6aa6308367bfcf484"},
            "headless":{"url":"https://b","sha256":"78da2f5aa99e9e0af7586d6bf82c04aae91165d53036720dabb26e855688f3ae"}}}"#;
        assert_eq!(Lock::parse(good).unwrap().version, "2.1.25");
        assert!(Lock::parse(&good.replace("\"schema\":1", "\"schema\":2")).is_err());
        assert!(Lock::parse(&good.replace("2.1.25", "2.1")).is_err());
        assert!(Lock::parse(&good.replace("https://a", "http://a")).is_err());
        assert!(Lock::parse(&good.replace("ee2dc3", "EE2DC3")).is_err());
        assert!(Lock::parse("not json").is_err());
    }

    #[test]
    fn locked_bytes_cache() {
        let resources = Resources::new(temp_root("cache"));
        let digest = sha256_hex(b"payload");
        assert!(resources.locked_bytes(&digest, "x", None).unwrap_err().to_string().contains("not cached"));
        let wrong = || Ok(b"other".to_vec());
        assert!(resources.locked_bytes(&digest, "x", Some(&wrong)).unwrap_err().to_string().contains("does not match"));
        assert!(!resources.cache_dir().join(&digest).exists());
        let right = || Ok(b"payload".to_vec());
        assert_eq!(resources.locked_bytes(&digest, "x", Some(&right)).unwrap(), b"payload");
        assert_eq!(resources.locked_bytes(&digest, "x", None).unwrap(), b"payload");
        fs::write(resources.cache_dir().join(&digest), b"tampered").unwrap();
        assert!(resources.locked_bytes(&digest, "x", None).unwrap_err().to_string().contains("corrupt"));
        let _ = fs::remove_dir_all(&resources.root);
    }

    #[test]
    fn headless_checksum_lookup() {
        let digest = "78da2f5aa99e9e0af7586d6bf82c04aae91165d53036720dabb26e855688f3ae";
        let listing = format!(
            "{d2}  factorio-headless_linux_2.1.2.tar.xz\n{digest} *factorio-headless_linux_2.1.25.tar.xz\n",
            d2 = "0".repeat(64)
        );
        assert_eq!(find_headless_checksum(&listing, "2.1.25").as_deref(), Some(digest));
        assert_eq!(find_headless_checksum(&listing, "2.1.2").as_deref(), Some("0".repeat(64).as_str()));
        assert_eq!(find_headless_checksum(&listing, "2.1.3"), None);
    }

    #[test]
    fn api_check_and_symbols() {
        let runtime = json!({"application_version": "1.2.3", "stage": "runtime",
            "classes": [{"name": "LuaGameScript", "methods": [{"name": "print"}], "attributes": [{"name": "tick"}]}],
            "events": [{"name": "on_tick"}], "concepts": [{"name": "MapPosition"}],
            "global_objects": [{"name": "game", "type": "LuaGameScript"}], "global_functions": [{"name": "log"}],
            "defines": [{"name": "direction", "values": [{"name": "north"}], "subkeys": [{"name": "sub", "values": [{"name": "x"}]}]}]});
        let prototype = json!({"application_version": "1.2.3", "stage": "prototype",
            "prototypes": [{"name": "ItemPrototype", "typename": "item", "properties": [{"name": "stack_size"}]}],
            "types": [{"name": "Color", "properties": [{"name": "r"}]}, {"name": "Inline", "inline": true}]});
        let docs = [("runtime-api.json", runtime.clone()), ("prototype-api.json", prototype.clone())];
        let read = |name: &str| Ok(serde_json::to_vec(&docs.iter().find(|(n, _)| *n == name).unwrap().1)?);
        check_api(read, "1.2.3").unwrap();
        assert!(check_api(read, "1.2.4").is_err());

        let rows = api_symbols(&runtime, &prototype);
        let names: Vec<&str> = rows.iter().map(|r| r["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            [
                "Color", "Color.r", "ItemPrototype", "ItemPrototype.stack_size", "LuaGameScript", "LuaGameScript.print",
                "LuaGameScript.tick", "MapPosition", "defines.direction", "defines.direction.north", "defines.direction.sub",
                "defines.direction.sub.x", "game", "log", "on_tick",
            ]
        );
        assert_eq!(
            json_line(&rows[2]),
            "{\"doc\":\"prototypes/ItemPrototype.html\",\"kind\":\"prototype\",\"name\":\"ItemPrototype\",\"stage\":\"prototype\",\"typename\":\"item\"}\n"
        );
        assert_eq!(rows[12]["doc"], "classes/LuaGameScript.html");
        assert_eq!(rows[11]["doc"], "defines.html#defines.direction.sub.x");
    }

    #[test]
    fn profiles_and_mod_lists() {
        assert_eq!(mod_list("base").unwrap()["mods"][0], json!({"name": "base", "enabled": true}));
        assert_eq!(mod_list("base").unwrap()["mods"][3], json!({"name": "space-age", "enabled": false}));
        assert!(mod_list("space-age").unwrap()["mods"].as_array().unwrap().iter().all(|m| m["enabled"] == json!(true)));
        assert!(mod_list("nope").is_err());
        let rows = prototype_rows(&json!({"item": {"b": {}, "a": {}}, "fluid": {"water": {}}}));
        assert_eq!(rows, [json!({"type": "fluid", "name": "water"}), json!({"type": "item", "name": "a"}), json!({"type": "item", "name": "b"})]);
    }

    /// Against the local install, if one is present: verify passes and the indexes regenerate byte-identically.
    #[test]
    fn local_install_verifies_and_indexes_match() {
        let resources = Resources::default();
        let lock = resources.load_lock().unwrap();
        if !resources.version_dir(&lock).join("headless").join(STAMP).is_file() {
            eprintln!("no local install of {}; skipping", lock.version);
            return;
        }
        verify(&resources).unwrap();
        let api = resources.api_files(&lock);
        let indexes = resources.version_dir(&lock).join("indexes");
        if let Ok(expected) = fs::read_to_string(indexes.join("api-symbols.jsonl")) {
            let rows = api_symbols(&read_json(&api.join("runtime-api.json")).unwrap(), &read_json(&api.join("prototype-api.json")).unwrap());
            assert_eq!(rows.iter().map(json_line).collect::<String>(), expected);
        }
        if let (Ok(data_raw), Ok(expected)) =
            (check_dump(&resources, &lock, "base"), fs::read_to_string(indexes.join("prototypes-base.jsonl")))
        {
            let rows = prototype_rows(&read_json(&data_raw).unwrap());
            assert_eq!(rows.iter().map(json_line).collect::<String>(), expected);
        }
    }
}
