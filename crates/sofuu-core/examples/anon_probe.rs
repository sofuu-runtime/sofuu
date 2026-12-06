use sofuu_core::infer::model::AnonBuffer;
#[cfg(target_os = "macos")]
fn rss() -> usize { #[repr(C)] struct I { v: u64, r: u64, m: u64, u: [u32;4], s: [u32;4], p: i32, c: i32 }
  extern "C" { fn mach_task_self() -> u32; fn task_info(t: u32, f: u32, i: *mut i32, c: *mut u32) -> i32; }
  let mut i = I { v:0,r:0,m:0,u:[0;4],s:[0;4],p:0,c:0 }; let mut c = (std::mem::size_of::<I>()/4) as u32;
  unsafe { task_info(mach_task_self(), 20, &mut i as *mut _ as *mut i32, &mut c); } i.r as usize }
fn main() {
    let base = rss();
    let n = 235_000_000usize; // ~940 MB of f32
    {
        let mut b = AnonBuffer::try_new(n).expect("alloc");
        for i in (0..n).step_by(4096) { b[i] = 1.0; }
        println!("ALLOC base={} now={} delta={}", base, rss(), rss()-base);
    }
    println!("DROP base={} now={} retained={}", base, rss(), rss().saturating_sub(base));
}
