//! Native scalar loops through the same container translation used at runtime.

use super::{Dispatch, Host, Root, View, scalar_loop_program, scalar_loop_wave_range, validator};
use crate::dxbc::{self, FourCC};
use crate::emit::{self, FixedWaveCaps, HostShader, host, with_device_wave_caps};
use crate::native::StageIo;

// Original #352 instruction bodies from adrianmjim (471e11b), as ported
// to the production emitter by MamaLeVrai (52a3bc4 and 2aa9847).
const SIMPLE64: &[u32] = &[
    0x7E14_0300,
    0x4A02_0081,
    0xBE82_0480,
    0xBE86_0380,
    0x8106_8106,
    0x4E02_0281,
    0x7D84_0280,
    0x8882_026A,
    0x8AFE_027E,
    0xBF89_FFFA,
    0x88FE_027E,
    0x7E00_0206,
];
const NESTED64: &[u32] = &[
    0x7E14_0300,
    0x3602_0083,
    0x4A02_0281,
    0x2C08_0084,
    0x4A08_0881,
    0xBE86_0380,
    0xBE82_0480,
    0xBE8C_0480,
    0x7E06_0304,
    0x8106_8106,
    0x4E06_0681,
    0x7D84_0680,
    0x888C_0C6A,
    0x8AFE_0C7E,
    0xBF89_FFFA,
    0x88FE_0C7E,
    0x4E02_0281,
    0x7D84_0280,
    0x8882_026A,
    0x8AFE_027E,
    0xBF89_FFF2,
    0x88FE_027E,
    0x7E00_0206,
];
const SIMPLE32: &[u32] = &[
    0x7E14_0300,
    0x4A02_0081,
    0xBE82_0380,
    0xBE86_0380,
    0x8106_8106,
    0x4E02_0281,
    0x7D84_0280,
    0x8802_026A,
    0x8A7E_027E,
    0xBF89_FFFA,
    0x887E_027E,
    0x7E00_0206,
];

const MIXED32: &[u32] = &[
    0x7E14_0300,
    0x4A02_0081,
    0x7E16_0280,
    0xBE82_0380,
    0xBE86_0387,
    0x8106_8306, // s6 starts at 7 and increments by 3 once per wave iteration.
    0x4A16_1681, // v11 counts only this lane's active iterations.
    0x4E02_0281,
    0x7D84_0280,
    0x8802_026A,
    0x8A7E_027E,
    0xBF89_FFF9,
    0x887E_027E, // Restore EXEC before every lane stores its result.
    0x4A00_1606, // v0 = v11 + s6.
];

const CONSECUTIVE64: &[u32] = &[
    0x7E14_0300,
    0x4A02_0081,
    0xBE86_0380,
    0xBE87_038B,
    0xBE82_0480,
    0x8106_8106, // First loop: s6 += 1.
    0x4E02_0281,
    0x7D84_0280,
    0x8882_026A,
    0x8AFE_027E,
    0xBF89_FFFA,
    0x88FE_027E,
    0x3602_1483,
    0x4A02_0281,
    0xBE82_0480, // Second trip count: (thread & 3) + 1.
    0x8106_8306,
    0x8107_8207, // Second loop: s6 += 3, s7 += 2.
    0x4E02_0281,
    0x7D84_0280,
    0x8882_026A,
    0x8AFE_027E,
    0xBF89_FFF9,
    0x88FE_027E,
    0x8106_0706,
    0x7E00_0206, // Both SGPRs feed the result after EXEC is restored.
];

fn wave32_mask_words(body: &[u32]) -> Vec<u32> {
    body.iter()
        .map(|&word| match word {
            0xBE82_0480 => 0xBE82_0380,
            0xBE8C_0480 => 0xBE8C_0380,
            0x8882_026A => 0x8802_026A,
            0x888C_0C6A => 0x880C_0C6A,
            0x8AFE_027E => 0x8A7E_027E,
            0x8AFE_0C7E => 0x8A7E_0C7E,
            0x88FE_027E => 0x887E_027E,
            0x88FE_0C7E => 0x887E_0C7E,
            _ => word,
        })
        .collect()
}

/// Encode the synthetic fixture as ACCC so translate() also has to parse
/// the program, build its IR and run the production selector. The unused
/// constant SGPRs need no record. The raw UAV's table is at s4, slot 1.
fn fixture(body: &[u32], width: u32, threads: [u16; 3]) -> Vec<u8> {
    let native = scalar_loop_program(body, width == 64, u32::from(threads[0]));
    let StageIo::Cs(cs) = native.io else {
        unreachable!()
    };
    let mut packet = [0u8; 0x1c];
    for (i, n) in threads.into_iter().enumerate() {
        packet[0x0c + 2 * i..0x0e + 2 * i].copy_from_slice(&n.to_le_bytes());
    }
    packet[0x12] = if width == 32 { 0x10 } else { 0 };
    packet[0x14] = if width == 32 { 1 } else { 3 }; // 16 VGPRs.
    packet[0x18..].copy_from_slice(&cs.rsrc2.to_le_bytes());

    let mut meta = [0u8; 0x18 + 32];
    meta[..4].copy_from_slice(&0x403u32.to_le_bytes());
    meta[4..8].copy_from_slice(&0x24u32.to_le_bytes());
    meta[8..12].copy_from_slice(&((native.code.len() / 4) as u32).to_le_bytes());
    meta[0x14..0x18].copy_from_slice(&[0x40, 4, 1, 0]);
    let record = &mut meta[0x18..];
    record[..8].copy_from_slice(&[0x41, 0, 0, 0, 3, 3, 0, 0]); // UAV, table.
    record[16] = 1; // Buffer.
    record[20..23].copy_from_slice(&[4, 4, 1]); // Descriptor size, SGPR, root slot.
    record[24..28].fill(0xff);

    let mut fspx = vec![0u8; 0x10 + 3 * 16];
    fspx[..4].copy_from_slice(b"FSPX");
    fspx[4..8].copy_from_slice(&1u32.to_le_bytes());
    fspx[8..12].copy_from_slice(&3u32.to_le_bytes());
    let entries: [(u32, &[u8]); 3] = [(0, &packet), (6, &native.code), (7, &meta)];
    for (i, (kind, data)) in entries.into_iter().enumerate() {
        let offset = fspx.len() as u32;
        let at = 0x10 + i * 16;
        fspx[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        fspx[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
        fspx[at + 8..at + 12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        fspx.extend_from_slice(data);
    }
    let size = fspx.len() as u32;
    fspx[12..16].copy_from_slice(&size.to_le_bytes());
    dxbc::build(&[(FourCC::ACCC, &fspx)])
}

const UNPINNED: (u32, u32) = (0, u32::MAX);

fn check_emit(bytes: &[u8], caps: Option<FixedWaveCaps>, range: (u32, u32)) -> HostShader {
    let shader =
        with_device_wave_caps(caps, || emit::translate(bytes)).expect("production translation");
    assert_eq!(scalar_loop_wave_range(&shader), range, "production PSV0");
    shader
}

fn validate(shader: &HostShader) {
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut validator) => {
            validator
                .validate(&mut shader.dxil.clone())
                .expect("DXIL validation");
            eprintln!("DXIL PASS");
        }
        Err(error) => eprintln!("DXIL SKIP: {error}"),
    }
}

fn check_case(body: &[u32], width: u32, want: [u32; 64]) {
    let bytes = fixture(body, width, [64, 1, 1]);
    let range = (width, width);
    let both = FixedWaveCaps::from_d3d12(32, 64, true, 0x66);
    validate(&check_emit(&bytes, both, range));
    if width == 32 {
        let only_32 = FixedWaveCaps::from_d3d12(32, 32, true, 0x66);
        validate(&check_emit(&bytes, only_32, range));
    } else {
        let only_64 = FixedWaveCaps::from_d3d12(64, 64, true, 0x66);
        validate(&check_emit(&bytes, only_64, range));
    }
    eprintln!("CPU PASS: production translation pins WaveSize({width}) for simulated capabilities");

    if std::env::var_os("VICTORY_WARP").is_some_and(|v| v == "1") {
        eprintln!("GPU SKIP: software adapter requested");
        return;
    }
    let _serial = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = match Host::new(false) {
        Ok(host) => host,
        Err(error) => {
            eprintln!("GPU SKIP: no physical SM 6.6 adapter: {error}");
            return;
        }
    };
    let adapter = host
        .adapter_name()
        .unwrap_or_else(|| "unknown adapter".into());
    let caps = host::fixed_wave_caps(&host.device);
    eprintln!("ADAPTER {adapter}: fixed-wave capability {caps:?}");
    if !caps.is_some_and(|caps| caps.supports(width)) {
        eprintln!("GPU SKIP: device does not report support for WaveSize({width})");
        return;
    }
    let shader = check_emit(&bytes, caps, range);
    validate(&shader);
    let (root, pso) = host
        .compute_pipeline(&shader)
        .expect("eligible device pipeline");
    let user = vec![0; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(user))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("eligible device dispatch/readback");
    assert_eq!(
        out[0].as_slice(),
        &want[..],
        "scalar readback after EXEC restoration"
    );
    eprintln!("GPU PASS: native WaveSize({width}), 64/64 dwords");
}

#[test]
fn issue352_simple64() {
    check_case(SIMPLE64, 64, [64; 64]);
}

#[test]
fn issue352_nested64() {
    check_case(NESTED64, 64, [16; 64]);
}

#[test]
fn issue352_simple32() {
    check_case(
        SIMPLE32,
        32,
        std::array::from_fn(|t| if t < 32 { 32 } else { 64 }),
    );
}

#[test]
fn nested32() {
    check_case(
        &wave32_mask_words(NESTED64),
        32,
        std::array::from_fn(|t| if t < 32 { 8 } else { 16 }),
    );
}

#[test]
fn mixed32() {
    check_case(
        MIXED32,
        32,
        std::array::from_fn(|t| {
            let count = if t < 32 { 32 } else { 64 };
            7 + 3 * count + t as u32 + 1
        }),
    );
}

#[test]
fn consecutive_loops() {
    let native = scalar_loop_program(&wave32_mask_words(CONSECUTIVE64), false, 64);
    let program = crate::spill::build(&native).expect("consecutive loop IR");
    let st = crate::structure::structure(&program).expect("structure");
    let order = crate::ir::reverse_postorder(&program.blocks);
    let latches: Vec<_> = order
        .into_iter()
        .filter(|&block| {
            program.blocks[block]
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_execnz")
        })
        .collect();
    let &[first, second] = latches.as_slice() else {
        panic!("expected two EXEC latches")
    };
    let crate::structure::LaneExit::Branch {
        taken, not_taken, ..
    } = st.exits[second]
    else {
        panic!("expected branch closing the second loop");
    };
    let write = |block: usize, reg| {
        program.blocks[block]
            .insts
            .iter()
            .find_map(|i| i.write(reg))
            .expect("scalar write")
    };
    let carried = crate::ir::Reg::S(6);
    assert!(
        program.blocks[taken]
            .phis
            .iter()
            .any(|phi| { phi.reg == carried && phi.args.contains(&write(first, carried)) }),
        "first latch's s6 feeds the second loop's phi"
    );
    for reg in [carried, crate::ir::Reg::S(7)] {
        let value = write(second, reg);
        assert!(
            program.blocks[not_taken]
                .insts
                .iter()
                .any(|i| i.read(reg) == Some(value))
        );
    }

    check_case(
        &wave32_mask_words(CONSECUTIVE64),
        32,
        std::array::from_fn(|t| if t < 32 { 63 } else { 95 }),
    );
    check_case(CONSECUTIVE64, 64, [95; 64]);
}

#[test]
fn capability_and_shape_exclusions() {
    let both = FixedWaveCaps::from_d3d12(32, 64, true, 0x66);
    let only_64 = FixedWaveCaps::from_d3d12(64, 64, true, 0x66);
    let bytes = fixture(SIMPLE32, 32, [64, 1, 1]);
    for caps in [
        FixedWaveCaps::from_d3d12(0, 64, true, 0x66),
        FixedWaveCaps::from_d3d12(64, 32, true, 0x66),
        FixedWaveCaps::from_d3d12(32, 64, false, 0x66),
        FixedWaveCaps::from_d3d12(32, 64, true, 0x65),
    ] {
        assert!(caps.is_none());
        check_emit(&bytes, caps, UNPINNED);
    }
    check_emit(&bytes, only_64, UNPINNED);
    for override_width in [0, 32, 64] {
        let before = super::lower::TEST_HOST_WAVE.replace(Some(override_width));
        check_emit(&bytes, both, UNPINNED);
        assert_eq!(
            with_device_wave_caps(both, emit::translation_fingerprint),
            with_device_wave_caps(None, emit::translation_fingerprint),
        );
        super::lower::TEST_HOST_WAVE.set(before);
    }
    check_emit(&bytes, both, (32, 32));
    check_emit(&bytes, None, UNPINNED);
    assert_ne!(
        with_device_wave_caps(both, emit::translation_fingerprint),
        with_device_wave_caps(only_64, emit::translation_fingerprint),
    );
    with_device_wave_caps(both, || {
        check_emit(&bytes, None, UNPINNED);
        let shader = emit::translate(&bytes).expect("outer device scope restored");
        assert_eq!(scalar_loop_wave_range(&shader), (32, 32));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let shader = emit::translate(&bytes).expect("worker without device capability");
                assert_eq!(scalar_loop_wave_range(&shader), UNPINNED);
            });
        });
    });
    check_emit(&bytes, None, UNPINNED);
    for threads in [[32, 2, 1], [128, 1, 1]] {
        check_emit(&fixture(SIMPLE64, 64, threads), both, UNPINNED);
    }
    let mut bypass = vec![
        0x7D88_00A0,
        0xBE8C_246A,
        0xBF88_0000 | (SIMPLE64.len() + 3) as u32,
    ];
    bypass.extend_from_slice(SIMPLE64);
    check_emit(&fixture(&bypass, 64, [64, 1, 1]), both, UNPINNED);
    eprintln!("CPU PASS: capability, override, worker scope, group shape and bypass exclusions");
}
