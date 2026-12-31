#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let mut fields = text.splitn(4, '\0');
    let mut args = vec![String::from("fixture.kaze")];
    args.extend(fields.next().unwrap_or_default().split('\n').take(32).map(str::to_owned));
    let config = fields.next().unwrap_or("{}");
    let agent_env = fields.next();
    let sofuu_env = fields.next();
    sofuu_core::fuzzing::agent_config(&args, config, agent_env, sofuu_env);
});
