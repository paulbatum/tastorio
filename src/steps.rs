//! The plan IR: step validation plus loading and saving plans in the exact JSON layout `tastorio/steps.py` writes
//! (header indented by one space, then one compact step per line).
//!
//! Port of `tastorio/steps.py`. The `Step`/`Plan` types live in `types.rs`.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::types::{Plan, Step, StepKind};

pub const DIRECTIONS: [&str; 8] = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"];
pub const INVENTORY_ROLES: [&str; 8] = ["fuel", "input", "output", "chest", "modules", "ammo", "wreck", "burnt_result"];
pub const PRIORITIES: [&str; 3] = ["left", "none", "right"];
pub const ACCELERATIONS: [&str; 4] = ["nothing", "accelerating", "braking", "reversing"];
pub const STEERING: [&str; 3] = ["left", "straight", "right"];
pub const MODIFIERS: [&str; 6] = ["walk_towards", "no_order", "wait_for", "cancel", "all", "split"];

/// Every step kind, in `steps.FIELDS` order.
pub const KINDS: [StepKind; 30] = {
    use StepKind::*;
    [
        Walk, Mine, Craft, CancelCraft, Build, Put, Take, Rotate, Recipe, Tech, Limit, Priority, Filter, Drop, Pick,
        Wait, Launch, Enter, Drive, Equip, Shoot, Throw, Send, NeverIdle, KeepWalking, KeepOnPath, KeepCrafting, Pause,
        Save, Speed,
    ]
};

/// The JSON name of a kind, e.g. `cancel_craft`.
pub fn kind_name(kind: StepKind) -> &'static str {
    use StepKind::*;
    match kind {
        Walk => "walk",
        Mine => "mine",
        Craft => "craft",
        CancelCraft => "cancel_craft",
        Build => "build",
        Put => "put",
        Take => "take",
        Rotate => "rotate",
        Recipe => "recipe",
        Tech => "tech",
        Limit => "limit",
        Priority => "priority",
        Filter => "filter",
        Drop => "drop",
        Pick => "pick",
        Wait => "wait",
        Launch => "launch",
        Enter => "enter",
        Drive => "drive",
        Equip => "equip",
        Shoot => "shoot",
        Throw => "throw",
        Send => "send",
        NeverIdle => "never_idle",
        KeepWalking => "keep_walking",
        KeepOnPath => "keep_on_path",
        KeepCrafting => "keep_crafting",
        Pause => "pause",
        Save => "save",
        Speed => "speed",
    }
}

pub fn parse_kind(name: &str) -> Option<StepKind> {
    KINDS.into_iter().find(|&k| kind_name(k) == name)
}

/// Fields a kind uses besides modifiers and comment (`steps.FIELDS`).
pub fn fields(kind: StepKind) -> &'static [&'static str] {
    use StepKind::*;
    match kind {
        Walk | Launch => &["x", "y"],
        Mine => &["x", "y", "amount", "ticks"],
        Craft | CancelCraft => &["recipe", "amount"],
        Build => &["x", "y", "item", "direction"],
        Put | Take => &["x", "y", "item", "amount", "inventory"],
        Rotate => &["x", "y", "reverse"],
        Recipe => &["x", "y", "recipe"],
        Tech => &["tech"],
        Limit => &["x", "y", "amount", "inventory"],
        Priority => &["x", "y", "input_priority", "output_priority"],
        Filter => &["x", "y", "item", "slot"],
        Drop | Throw => &["x", "y", "item"],
        Pick | Wait => &["ticks"],
        Enter | NeverIdle | KeepWalking | KeepOnPath | KeepCrafting | Pause => &[],
        Drive => &["ticks", "acceleration", "steering"],
        Equip => &["item", "amount", "inventory"],
        Shoot => &["x", "y", "ticks"],
        Send => &["x", "y", "amount"],
        Save => &["name"],
        Speed => &["speed"],
    }
}

/// Python's `repr` of a tuple of strings, for error messages.
fn py_tuple(values: &[&str]) -> String {
    format!("({})", values.iter().map(|v| format!("'{v}'")).collect::<Vec<_>>().join(", "))
}

/// `Step.__post_init__`: enumerated string fields must be in their allow-lists.
pub fn validate_step(step: &Step) -> Result<()> {
    let checks: [(&str, &Option<String>, &[&str]); 6] = [
        ("direction", &step.direction, &DIRECTIONS),
        ("inventory", &step.inventory, &INVENTORY_ROLES),
        ("input_priority", &step.input_priority, &PRIORITIES),
        ("output_priority", &step.output_priority, &PRIORITIES),
        ("acceleration", &step.acceleration, &ACCELERATIONS),
        ("steering", &step.steering, &STEERING),
    ];
    for (name, value, allowed) in checks {
        if let Some(value) = value
            && !allowed.contains(&value.as_str())
        {
            bail!("{} step: {name} must be one of {}, not '{value}'", kind_name(step.kind), py_tuple(allowed));
        }
    }
    Ok(())
}

impl Plan {
    pub fn new(goal: impl Into<String>, seed: Option<u64>) -> Self {
        Self { goal: goal.into(), seed, map_gen_settings: None, steps: Vec::new() }
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let plan: Plan = serde_json::from_str(text)?;
        for (i, step) in plan.steps.iter().enumerate() {
            validate_step(step).with_context(|| format!("step {}", i + 1))?;
        }
        Ok(plan)
    }

    /// The JSON text `Plan.to_json` writes.
    pub fn to_json(&self) -> String {
        let mut header = serde_json::Map::new();
        header.insert("goal".into(), Value::from(self.goal.clone()));
        header.insert("seed".into(), self.seed.map_or(Value::Null, Value::from));
        header.insert("map_gen_settings".into(), self.map_gen_settings.clone().unwrap_or(Value::Null));
        let header = pyjson::dumps_indent(&Value::Object(header), 1);
        let header = &header[..header.len() - 2];
        let steps: Vec<String> = self
            .steps
            .iter()
            .map(|step| format!("  {}", pyjson::dumps(&serde_json::to_value(step).expect("steps serialise"))))
            .collect();
        format!("{header},\n \"steps\": [\n{}\n ]\n}}\n", steps.join(",\n"))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&text).with_context(|| format!("loading plan {}", path.display()))
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_json()).with_context(|| format!("writing {}", path.display()))
    }
}

/// JSON text formatted like Python's `json.dumps` (`ensure_ascii`, `repr`-style floats, `", "`/`": "` separators).
pub mod pyjson {
    use super::*;

    /// Python's `repr(float)`: shortest round-trip digits, `.0` on integers, exponent outside `1e-4..1e16`.
    pub fn float_repr(value: f64) -> String {
        if value.is_nan() {
            return "NaN".into();
        }
        if value.is_infinite() {
            return if value > 0.0 { "Infinity".into() } else { "-Infinity".into() };
        }
        let sci = format!("{value:e}");
        let (mantissa, exponent) = sci.split_once('e').expect("{:e} has an exponent");
        let exponent: i32 = exponent.parse().expect("integer exponent");
        if value == 0.0 || (-4..16).contains(&exponent) {
            let fixed = format!("{value}");
            if fixed.contains('.') { fixed } else { fixed + ".0" }
        } else {
            format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
        }
    }

    pub fn write_str(out: &mut String, text: &str) {
        out.push('"');
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                ' '..='~' => out.push(c),
                _ => {
                    let mut units = [0u16; 2];
                    for unit in c.encode_utf16(&mut units) {
                        let _ = write!(out, "\\u{unit:04x}");
                    }
                }
            }
        }
        out.push('"');
    }

    fn write_number(out: &mut String, number: &serde_json::Number) {
        match (number.as_i64(), number.as_u64()) {
            (Some(i), _) => {
                let _ = write!(out, "{i}");
            }
            (_, Some(u)) => {
                let _ = write!(out, "{u}");
            }
            _ => out.push_str(&float_repr(number.as_f64().unwrap_or(f64::NAN))),
        }
    }

    fn write(out: &mut String, value: &Value, indent: Option<usize>, level: usize) {
        let newline = |out: &mut String, level: usize| {
            if let Some(indent) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(indent * level));
            }
        };
        let separator = if indent.is_some() { "," } else { ", " };
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => write_number(out, n),
            Value::String(s) => write_str(out, s),
            Value::Array(items) if items.is_empty() => out.push_str("[]"),
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(separator);
                    }
                    newline(out, level + 1);
                    write(out, item, indent, level + 1);
                }
                newline(out, level);
                out.push(']');
            }
            Value::Object(map) if map.is_empty() => out.push_str("{}"),
            Value::Object(map) => {
                out.push('{');
                for (i, (key, item)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(separator);
                    }
                    newline(out, level + 1);
                    write_str(out, key);
                    out.push_str(": ");
                    write(out, item, indent, level + 1);
                }
                newline(out, level);
                out.push('}');
            }
        }
    }

    /// `json.dumps(value)`.
    pub fn dumps(value: &Value) -> String {
        let mut out = String::new();
        write(&mut out, value, None, 0);
        out
    }

    /// `json.dumps(value, indent=indent)`.
    pub fn dumps_indent(value: &Value, indent: usize) -> String {
        let mut out = String::new();
        write(&mut out, value, Some(indent), 0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(path: &str) -> Option<std::path::PathBuf> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        path.is_file().then_some(path)
    }

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (3.0, "3.0"),
            (-11.0, "-11.0"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (-17.140625, "-17.140625"),
            (0.1, "0.1"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1e16, "1e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (1.5e-7, "1.5e-07"),
            (2.5e300, "2.5e+300"),
        ];
        for (value, text) in cases {
            assert_eq!(pyjson::float_repr(value), text, "{value}");
        }
    }

    #[test]
    fn dumps_matches_python() {
        let value: Value = serde_json::from_str(r#"{"a": [1, 2.5, "é\n"], "b": {}, "c": [], "d": null, "e": 6}"#).unwrap();
        assert_eq!(pyjson::dumps(&value), r#"{"a": [1, 2.5, "\u00e9\n"], "b": {}, "c": [], "d": null, "e": 6}"#);
        assert_eq!(
            pyjson::dumps_indent(&value, 1),
            "{\n \"a\": [\n  1,\n  2.5,\n  \"\\u00e9\\n\"\n ],\n \"b\": {},\n \"c\": [],\n \"d\": null,\n \"e\": 6\n}"
        );
        assert_eq!(pyjson::dumps(&Value::from("😀")), r#""\ud83d\ude00""#);
    }

    #[test]
    fn validation_rejects_bad_enums() {
        let mut step = Step::new(StepKind::Build);
        step.direction = Some("east".into());
        assert!(validate_step(&step).is_ok());
        step.direction = Some("up".into());
        let message = validate_step(&step).unwrap_err().to_string();
        assert_eq!(
            message,
            "build step: direction must be one of ('north', 'northeast', 'east', 'southeast', 'south', 'southwest', \
             'west', 'northwest'), not 'up'"
        );
        let mut step = Step::new(StepKind::Put);
        step.inventory = Some("trunk".into());
        assert!(validate_step(&step).is_err());
        assert!(Plan::from_json(r#"{"goal": "g", "steps": [{"kind": "drive", "steering": "up"}]}"#).is_err());
        assert!(Plan::from_json(r#"{"goal": "g", "steps": [{"kind": "fly"}]}"#).is_err());
        assert!(Plan::from_json(r#"{"goal": "g", "steps": [{"kind": "walk", "z": 1}]}"#).is_err());
    }

    #[test]
    fn kinds_round_trip() {
        for kind in KINDS {
            assert_eq!(parse_kind(kind_name(kind)), Some(kind));
            assert_eq!(serde_json::to_value(kind).unwrap(), Value::from(kind_name(kind)));
        }
        assert!(fields(StepKind::Mine).contains(&"ticks"));
    }

    #[test]
    fn small_plan_layout() {
        let mut plan = Plan::new("research automation", None);
        assert_eq!(plan.to_json(), "{\n \"goal\": \"research automation\",\n \"seed\": null,\n \"map_gen_settings\": null,\n \"steps\": [\n\n ]\n}\n");
        let mut walk = Step::new(StepKind::Walk);
        walk.x = Some(1.0);
        walk.y = Some(-2.5);
        plan.steps.push(walk);
        plan.steps.push(Step::new(StepKind::NeverIdle));
        let text = plan.to_json();
        assert!(text.ends_with(" \"steps\": [\n  {\"kind\": \"walk\", \"x\": 1.0, \"y\": -2.5},\n  {\"kind\": \"never_idle\"}\n ]\n}\n"));
        assert_eq!(Plan::from_json(&text).unwrap(), plan);
    }

    #[test]
    fn python_written_plans_round_trip_byte_exact() {
        for name in ["plans/milestone1-steel-axe.json", "plans/milestone0-burner.json", "plans/milestone1-steel-axe-3210708451.json"] {
            let Some(path) = fixture(name) else { continue };
            let text = std::fs::read_to_string(&path).unwrap();
            let plan = Plan::load(&path).unwrap();
            assert!(!plan.steps.is_empty());
            assert_eq!(plan.to_json(), text, "{name}");
            let out = std::env::temp_dir().join(format!("tastorio-steps-test-{}.json", std::process::id()));
            plan.save(&out).unwrap();
            assert_eq!(Plan::load(&out).unwrap(), plan);
            std::fs::remove_file(out).unwrap();
        }
    }
}
