// domains/robotics/capability_manifest.rs — the robotics domain's registered
// Kaze capability manifest.
//
// Kaze's core adapter (`domains/kaze`) knows no domain nouns. It asks the
// registered manifests for family/alias/telemetry vocabulary, operation
// arity contracts, simulator-state validation, pin validation, and optional
// host factories. Every physical capability noun and simulator behaviour
// lives here (KAZE-AND-ROBOTICS-RELIABILITY §1.2, M0.11).

use serde_json::Value as Json;

use crate::sfs::caps::{self, CapHost, CapabilityManifest, HostBuild};

/// Families owned by the robotics domain (in addition to the core families).
pub const FAMILIES: &[&str] = &["drone", "rover", "sensor"];

/// Instance aliases resolved to robotics families.
pub const ALIASES: &[(&str, &str)] = &[
    ("lidar", "sensor"),
    ("camera", "sensor"),
    ("thermostat", "sensor"),
    ("probe", "sensor"),
    ("fan", "device"),
    ("mister", "device"),
    ("pump", "device"),
    ("relay", "device"),
    ("valve", "device"),
    ("motor", "device"),
    ("light", "device"),
];

/// Families that must be fenced against live side effects until explicitly
/// granted and policy-checked.
pub const HARDWARE_FAMILIES: &[&str] = &["drone", "rover", "sensor", "device"];

/// The families an explicitly selected physical test simulator may answer.
pub const PHYSICAL_TEST_FAMILIES: &[&str] = &["drone", "rover"];

/// Bare telemetry names (`when battery < 20%`) read through the script's sole
/// hardware family.
pub const TELEMETRY: &[&str] = &[
    "battery", "altitude", "heading", "speed", "position", "temperature", "humidity", "distance",
    "armed",
];

/// Allowed argument counts for one operation, or `None` when unknown.
/// Format: (family, op, min_args, max_args).
pub const OPS: &[(&str, &str, usize, usize)] = &[
    ("drone", "arm", 0, 0),
    ("drone", "land", 0, 0),
    ("drone", "rtl", 0, 0),
    ("drone", "hold", 0, 0),
    ("drone", "stop", 0, 0),
    ("drone", "takeoff", 1, 1),
    ("drone", "goto", 1, 3),
    ("drone", "telemetry", 1, 1),
    ("rover", "forward", 0, 1),
    ("rover", "backward", 0, 1),
    ("rover", "turn_left", 1, 1),
    ("rover", "turn_right", 1, 1),
    ("rover", "stop", 0, 0),
    ("rover", "telemetry", 1, 1),
    ("sensor", "temperature", 0, 0),
    ("sensor", "humidity", 0, 0),
    ("sensor", "distance", 0, 0),
    ("sensor", "front_distance", 0, 0),
    ("sensor", "read", 1, 1),
    ("sensor", "telemetry", 1, 1),
    ("device", "set_relay", 2, 2),
    ("device", "set_duty", 2, 2),
    ("device", "pulse", 2, 2),
    ("device", "read_gpio", 1, 1),
];

/// The modelled machine behind a physical test simulation.
#[derive(Clone, Debug)]
pub struct SimMachine {
    pub battery: f64,
    pub armed: bool,
    pub altitude_m: f64,
    pub on_ground: bool,
    pub lat: f64,
    pub lon: f64,
    pub heading: f64,
    pub speed: f64,
    pub distance: f64,
}

impl Default for SimMachine {
    fn default() -> Self {
        SimMachine {
            battery: 100.0,
            armed: false,
            altitude_m: 0.0,
            on_ground: true,
            lat: 0.0,
            lon: 0.0,
            heading: 0.0,
            speed: 0.0,
            distance: 2.0,
        }
    }
}

#[inline(never)]
fn sim_number(key: &str, raw: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("E_CAP_INVALID: --sim {}: '{}' is not a finite number", key, raw))
}

#[inline(never)]
fn sim_boolean(key: &str, raw: &str) -> Result<bool, String> {
    match raw {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(format!("E_CAP_INVALID: --sim {}: '{}' is not a boolean", key, raw)),
    }
}

fn sim_f64(v: f64) -> Json {
    serde_json::Number::from_f64(v)
        .map(Json::Number)
        .unwrap_or(Json::Null)
}

#[inline(never)]
fn sim_finite_arg(args: &[Json], idx: usize, message: &'static str) -> Result<f64, String> {
    args.get(idx)
        .and_then(Json::as_f64)
        .filter(|n| n.is_finite())
        .ok_or_else(|| message.to_string())
}

impl SimMachine {
    /// Build a machine state from `key=value,key=value` overrides.
    pub fn from_spec(spec: &str) -> Result<Self, String> {
        let mut state = SimMachine::default();
        state.apply_overrides(spec)?;
        Ok(state)
    }

    /// `key=value,key=value` overrides for reproducible simulation scenarios.
    pub fn apply_overrides(&mut self, spec: &str) -> Result<(), String> {
        for pair in spec.split(',') {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| format!("E_CAP_INVALID: --sim expects key=value, got '{}'", pair))?;
            let key = k.trim();
            let raw = v.trim();
            match key {
                "battery" => self.battery = sim_number(key, raw)?,
                "altitude" => self.altitude_m = sim_number(key, raw)?,
                "heading" => self.heading = sim_number(key, raw)?,
                "speed" => self.speed = sim_number(key, raw)?,
                "distance" | "front_distance" => self.distance = sim_number(key, raw)?,
                "lat" => self.lat = sim_number(key, raw)?,
                "lon" => self.lon = sim_number(key, raw)?,
                "armed" => self.armed = sim_boolean(key, raw)?,
                "on_ground" => self.on_ground = sim_boolean(key, raw)?,
                other => {
                    return Err(format!(
                        "E_CAP_INVALID: --sim: unknown key '{}'; the test simulator models a vehicle \
                         (battery, altitude, heading, speed, distance, lat, lon, armed, on_ground)",
                        other
                    ))
                }
            }
        }
        Ok(())
    }

    fn drain(&mut self, amount: f64) {
        self.battery = (self.battery - amount).max(0.0);
    }
}

/// Physical test simulation only (`drone` and `rover` when explicitly selected).
pub struct SimHost {
    pub state: SimMachine,
    selected: Vec<String>,
    blocked_live: Vec<String>,
}

impl SimHost {
    pub fn new(state: SimMachine) -> Self {
        Self::with_simulated(state, Vec::new())
    }

    pub fn with_simulated(state: SimMachine, physical_sim: Vec<String>) -> Self {
        let selected = physical_sim
            .into_iter()
            .filter(|family| PHYSICAL_TEST_FAMILIES.contains(&family.as_str()))
            .collect();
        SimHost { state, selected, blocked_live: Vec::new() }
    }

    pub fn with_configuration(
        state: SimMachine,
        physical_sim: Vec<String>,
        blocked_live: Vec<String>,
    ) -> Self {
        let mut host = Self::with_simulated(state, physical_sim);
        host.blocked_live = blocked_live;
        host
    }

    pub fn serves(&self, family: &str) -> bool {
        self.selected.iter().any(|selected| selected == family)
    }

    fn telemetry(&self, family: &str, field: &str) -> Result<Json, String> {
        match (family, field) {
            ("drone", "battery") => Ok(sim_f64(self.state.battery)),
            ("drone", "altitude") => Ok(sim_f64(self.state.altitude_m)),
            ("drone", "heading") => Ok(sim_f64(self.state.heading)),
            ("drone", "speed") => Ok(sim_f64(self.state.speed)),
            ("drone", "armed") => Ok(Json::Bool(self.state.armed)),
            ("drone", "latitude" | "lat") => Ok(sim_f64(self.state.lat)),
            ("drone", "longitude" | "lon") => Ok(sim_f64(self.state.lon)),
            ("rover", "battery") => Ok(sim_f64(self.state.battery)),
            ("rover", "heading") => Ok(sim_f64(self.state.heading)),
            ("rover", "speed") => Ok(sim_f64(self.state.speed)),
            ("rover", "armed") => Ok(Json::Bool(self.state.armed)),
            ("rover", "distance") => Ok(sim_f64(self.state.distance)),
            _ => Err(format!(
                "E_CAP_MISSING: the simulated {} has no '{}' reading",
                family, field
            )),
        }
    }
}

impl CapHost for SimHost {
    fn actions(&self) -> &[caps::Action] { &[] }
    fn logs(&self) -> &[(String, String)] { &[] }

    fn handles(&self, family: &str) -> bool {
        self.serves(family)
    }

    fn call(&mut self, family: &str, op: &str, args: &[Json]) -> Result<Json, String> {
        if !PHYSICAL_TEST_FAMILIES.contains(&family) {
            return Err(format!(
                "E_CAP_MISSING: the physical test simulator has no backend for {}.{}",
                family, op
            ));
        }
        if self.blocked_live.iter().any(|selected| selected == family) {
            return Err(format!(
                "E_CAP_DENIED: live {}.{} is disabled until hardware policy and safety checks are verified",
                family, op
            ));
        }
        if !self.serves(family) {
            return Err(format!(
                "E_CAP_MISSING: no physical test simulator was selected for {}; \
                 select it explicitly for a test, e.g. --cap {}=sim",
                family, family
            ));
        }
        match (family, op) {
            ("drone", "arm") => {
                self.state.armed = true;
                self.state.drain(1.0);
                Ok(Json::Null)
            }
            ("drone", "takeoff") => {
                if !self.state.armed {
                    return Err("E_CAP_DENIED: the drone is not armed; write 'arm drone' first".to_string());
                }
                let altitude = sim_finite_arg(
                    args,
                    0,
                    "E_KAZE_RANGE: drone.takeoff needs a finite altitude in meters",
                )?;
                self.state.altitude_m = altitude;
                self.state.on_ground = false;
                self.state.drain(1.0);
                Ok(Json::Null)
            }
            ("drone", "goto") => {
                if !self.state.on_ground {
                    let lat = sim_finite_arg(args, 0, "E_KAZE_RANGE: drone.goto requires finite numeric arguments")?;
                    let (lon, alt) = if args.len() >= 3 {
                        (
                            sim_finite_arg(args, 1, "E_KAZE_RANGE: drone.goto requires finite numeric arguments")?,
                            sim_finite_arg(args, 2, "E_KAZE_RANGE: drone.goto requires finite numeric arguments")?,
                        )
                    } else {
                        (
                            self.state.lon,
                            sim_finite_arg(args, 1, "E_KAZE_RANGE: drone.goto requires finite numeric arguments")?,
                        )
                    };
                    self.state.lat = lat;
                    self.state.lon = lon;
                    self.state.altitude_m = alt;
                    self.state.drain(1.0);
                    Ok(Json::Null)
                } else {
                    Err("E_CAP_DENIED: the drone is on the ground; take off before flying to a point".to_string())
                }
            }
            ("drone", "rtl") | ("drone", "land") => {
                self.state.altitude_m = 0.0;
                self.state.on_ground = true;
                self.state.speed = 0.0;
                if op == "rtl" {
                    self.state.lat = 0.0;
                    self.state.lon = 0.0;
                }
                Ok(Json::Null)
            }
            ("drone", "hold") | ("drone", "stop") | ("rover", "stop") => {
                self.state.speed = 0.0;
                Ok(Json::Null)
            }
            ("drone", "telemetry") | ("rover", "telemetry") => {
                self.telemetry(family, &caps::str_at(args, 0))
            }
            ("rover", "forward") => {
                self.state.speed = caps::num_at(args, 0, 1.0);
                Ok(Json::Null)
            }
            ("rover", "backward") => {
                self.state.speed = -caps::num_at(args, 0, 1.0).abs();
                Ok(Json::Null)
            }
            ("rover", "turn_left") => {
                let degrees = sim_finite_arg(
                    args,
                    0,
                    "E_KAZE_RANGE: rover.turn_left needs a finite angle in degrees",
                )?;
                self.state.heading = (self.state.heading + degrees) % 360.0;
                Ok(Json::Null)
            }
            ("rover", "turn_right") => {
                let degrees = sim_finite_arg(
                    args,
                    0,
                    "E_KAZE_RANGE: rover.turn_right needs a finite angle in degrees",
                )?;
                self.state.heading = (self.state.heading - degrees) % 360.0;
                Ok(Json::Null)
            }
            _ => Err(format!("E_CAP_MISSING: embedded Kaze has no available backend for {}.{}", family, op)),
        }
    }
}

fn validate_sim_overrides(spec: &str) -> Result<(), String> {
    SimMachine::from_spec(spec).map(|_| ())
}

fn build_sim_host(
    spec: &str,
    selected: &[String],
    blocked_live: &[String],
) -> Option<Box<dyn CapHost>> {
    if selected.is_empty() {
        return None;
    }
    let state = SimMachine::from_spec(spec).unwrap_or_default();
    Some(Box::new(SimHost::with_configuration(
        state,
        selected.to_vec(),
        blocked_live.to_vec(),
    )))
}

/// Validate the `--pin name=<line>` / `--cap device=gpio` pairing.
pub fn validate_pins(
    backends: &[(String, String)],
    pins: &[(String, u16)],
) -> Result<(), String> {
    let gpio = backends
        .iter()
        .any(|(family, backend)| caps::family_of(family) == "device" && backend.trim() == "gpio");
    if !pins.is_empty() && !gpio {
        return Err(format!("--pin needs --cap device=gpio ({} pin(s))", pins.len()));
    }
    if gpio && pins.is_empty() {
        return Err("--cap device=gpio needs a --pin <name>=<line>".to_string());
    }
    Ok(())
}

/// Build the robotics live host when a grant selects live hardware or GPIO.
fn build_host(req: &HostBuild<'_>) -> Result<Option<Box<dyn CapHost>>, String> {
    let wants_live = !req.pins.is_empty()
        || req.backends.iter().any(|(family, backend)| {
            caps::family_of(family) == "drone"
                && !backend.trim().is_empty()
                && backend.trim() != "sim"
        });
    if !wants_live {
        return Ok(None);
    }
    let live = super::kaze_live::LiveHost::new(
        req.sim.clone(),
        req.backends,
        req.pins,
        req.simulated.clone(),
        req.blocked_live.clone(),
        req.alert_sink.clone(),
    )?;
    Ok(Some(Box::new(live)))
}

/// The robotics domain's registered capability manifest.
pub static ROBOTICS_MANIFEST: CapabilityManifest = CapabilityManifest {
    domain: "robotics",
    families: FAMILIES,
    aliases: ALIASES,
    hardware_families: HARDWARE_FAMILIES,
    physical_test_families: PHYSICAL_TEST_FAMILIES,
    telemetry: TELEMETRY,
    ops: OPS,
    validate_sim_overrides: Some(validate_sim_overrides),
    build_sim_host: Some(build_sim_host),
    validate_pins: Some(validate_pins),
    build_host: Some(build_host),
};
