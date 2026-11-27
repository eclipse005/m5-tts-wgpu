//! Real-prompt encode parity: GPU quantisation must produce the exact same
//! tokens as the CPU twin on all three reference WAVs used by the gate.
//!
//! Skips (rather than fails) on a machine without the M5-TTS checkpoint.

use m5_tts_wgpu::audio::prepare_prompt;
use m5_tts_wgpu::codec::Codec;
use m5_tts_wgpu::device::Device;
use m5_tts_wgpu::ops;
use std::path::Path;

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn encode_codes_gpu_matches_cpu_on_real_prompts() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let dir = Path::new(r"D:\M5-TTS\weights\M5-TTS-Audio-Tokenizer");
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIP: M5-TTS codec checkpoint not present");
        return;
    }
    let Ok(gpu_dev) = Device::open("gpu") else {
        eprintln!("SKIP: no GPU adapter");
        return;
    };
    let gpu = Codec::load(dir, gpu_dev, 24000).unwrap();
    let cpu = Codec::load(dir, Device::Cpu, 24000).unwrap();
    for wav in [
        r"D:\M5-TTS\assets\aslp_default_voice.wav",
        r"D:\M5-TTS\assets\aslp_default_voice_44k.wav",
        r"D:\M5-TTS\assets\aslp_default_voice_long10s.wav",
    ] {
        if !Path::new(wav).exists() {
            continue;
        }
        let samples = prepare_prompt(Path::new(wav), 24000).unwrap();
        let ga = gpu.device().tensor([1, samples.len()], &samples).unwrap();
        let ca = cpu.device().tensor([1, samples.len()], &samples).unwrap();
        let genc = gpu.seanet_encode(&ga).unwrap();
        let cenc = cpu.seanet_encode(&ca).unwrap();
        let mut gtm = gpu
            .device()
            .uninit([genc.shape()[1], genc.shape()[0]])
            .unwrap();
        let mut ctm = cpu
            .device()
            .uninit([cenc.shape()[1], cenc.shape()[0]])
            .unwrap();
        ops::transpose(gpu.device(), &genc, &mut gtm).unwrap();
        ops::transpose(cpu.device(), &cenc, &mut ctm).unwrap();
        let gtr = gpu.encoder_transformer(&gtm).unwrap();
        let ctr = cpu.encoder_transformer(&ctm).unwrap();
        let mut gcf = gpu
            .device()
            .uninit([gtr.shape()[1], gtr.shape()[0]])
            .unwrap();
        let mut ccf = cpu
            .device()
            .uninit([ctr.shape()[1], ctr.shape()[0]])
            .unwrap();
        ops::transpose(gpu.device(), &gtr, &mut gcf).unwrap();
        ops::transpose(cpu.device(), &ctr, &mut ccf).unwrap();
        let gd = gpu.encoder_downsample(&gcf).unwrap();
        let cd = cpu.encoder_downsample(&ccf).unwrap();
        let gc = gpu.encode_codes(&gd).unwrap();
        let cc = cpu.encode_codes(&cd).unwrap();
        let diffs = gc.iter().zip(&cc).filter(|(a, b)| a != b).count();
        assert_eq!(gc.len(), cc.len(), "{wav}: code count");
        assert_eq!(diffs, 0, "{wav}: {diffs} token diffs");
    }
}
