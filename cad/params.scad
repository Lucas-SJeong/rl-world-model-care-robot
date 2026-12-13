// 모비 3D 부품 공용 변수
// 치수 상태 표시:  [확정] 공식 도면·판매 정보  [가정] 확인 전 임시 값  [실측] 실물로 재서 바꿀 값
// 실물과 다르면 여기 숫자만 고친다. 부품 파일에는 숫자를 직접 쓰지 않는다.

// ---------- 출력 공차 ----------
// 학원 프린터 시험 출력(공차 시험 조각) 결과로 고친다.
fit_clear   = 0.3;   // 끼움 여유 기본값 [실측] 위험 부품은 0.3 / 0.5 두 벌 출력
loose_clear = 1.0;   // 헐겁게 놓이는 장비 외곽 여유 (오린, D435 등)

// 나사 구멍 지름 (관통, 나사가 손으로 들어가는 크기) [실측]
m2_hole   = 2.4;
m25_hole  = 2.9;
m3_hole   = 3.3;
m3_head_d = 6.0;     // M3 나사 머리 지름 (카운터보어용)
m3_nut_af = 5.5;     // M3 너트 맞변 거리
m3_nut_h  = 2.4;
m3_insert_hole = 4.0; // M3 열압입 인서트 구멍 [실측] 3.8 / 4.0 / 4.2 중 선택

// ---------- 출력 규칙 ----------
max_part_len        = 220;  // 부품 하나 최대 길이 (외주 FDM 한계 250mm 안팎)
max_part_len_school = 170;  // 학원 Bambu Lab A1 mini 출력 크기 180x180x180mm. 학원에서 다시 뽑을 부품은 이 안으로
wall         = 2.4;  // 기본 벽 두께 (0.4 노즐 6줄)

// ---------- TB3 와플 플레이트 (TB3 Waffle Plate-IPL-01, 903-0259-000) ----------
// 출처: ROBOTIS 다운로드센터 도면 tb3_waffle_plate-ipl-01.pdf (2017-10-16, "참고용"). [도면] = 이 도면에서 읽은 값
// 한 장: 137.6 x 73.5mm(가장자리 나사 귀 포함), 두께 9mm. 버거는 8장으로 4층 → 긴 변끼리 2장을 이어 한 층(약 138 x 138mm)
// 구멍: 가장자리 귀 M3 Ø3.2 12개, 안쪽 M2.5 Ø2.6 20개, 6mm 리벳 구멍 격자 (12mm 간격)
waffle_pitch_x = 12;   // 안쪽 격자 간격 [도면] 실물로 한 번 확인
waffle_pitch_y = 12;   // [도면]
waffle_hole_d  = 6.0;  // 안쪽 격자 구멍 = 6mm 리벳 구멍 [도면 그림] M3 볼트는 와셔와 함께
waffle_tab_hole_d = 3.2; // 가장자리 귀 M3 구멍 [도면]
waffle_thick   = 9.0;  // 판 두께 [도면]
waffle_plate_l = 137.6; // 한 장 긴 변, 귀 포함 [도면]
waffle_plate_w = 73.5;  // 한 장 짧은 변, 귀 포함 [도면]
waffle_tab_span = 128;  // 긴 변 양 끝 귀 구멍 중심 간격 [도면]

// ---------- Jetson Orin Nano 개발 키트 ----------
orin_l = 100;     // 외곽 가로 [확정] (판매처 100x79x21)
orin_w = 79;      // 외곽 세로 [확정]
orin_h = 21;      // 발 포함 높이 [확정]
// 캐리어 보드 장착 구멍: NVIDIA 공개 문서에 좌표 없음 (PCB 설계 파일에만 있음).
// 원래 Jetson Nano 개발 키트(86x58)와 같다고 가정. 실물로 확인 [가정]
orin_hole_dx = 86;
orin_hole_dy = 58;
orin_hole_d  = m25_hole;   // M2.5 가정 [가정]
orin_fan_clear = 20;       // 방열 팬 위로 비울 높이 [확정 규칙]

// ---------- RealSense D435 ----------
d435_l = 90;      // [확정]
d435_h = 25;      // [확정]
d435_d = 25;      // [확정] 앞뒤 두께
// 뒷면 M3 장착 구멍 2개. 간격 45mm는 흔히 쓰이는 값이지만 이 PC에서 도면 확인 못 함 [가정]
d435_m3_spacing  = 45;
d435_m3_offset_x = 0;     // 몸체 가로 중심에서 구멍 쌍 중심까지 [가정]
d435_m3_z        = 12.5;  // 바닥에서 구멍 중심 높이 (몸체 높이 절반) [가정]
d435_m3_depth    = 3;     // 나사산 깊이 [확정] 데이터시트 "M3, 깊이 3mm"
d435_slot        = 3;     // 구멍 위치 불확실성 흡수용 좌우 긴 홈 길이
// 나사 잠금 USB-C 커넥터: 몸체 왼쪽 끝 면. 커넥터 몸통이 일반 USB-C보다 넓다 [실측]
d435_usb_conn_w = 16;
d435_usb_conn_h = 12;
d435_usb_clear  = 35;     // 커넥터 + 케이블 꺾임 공간 (끝 면에서 바깥으로)

// ---------- STS3215 서보 ----------
// 출처: SO-ARM100 저장소 STEP/SO100/STS3215_03a.step (Apache 2.0). [STEP] = 이 모델에서 읽은 값
// 서보 좌표: 몸체 가운데가 원점, 길이 x, 폭 y, 출력축 방향 +z. 출력축은 +x 쪽 끝에 있다.
// 아랫면(-z)에 보조 혼(idler)과 커넥터 2개가 있다. 케이스 나사 구멍은 M2 자가 탭(Ø1.5)으로 보임.
sts_l = 45.4;     // 몸체 길이 [STEP] (판매처 45.2)
sts_w = 24.8;     // 몸체 폭 [STEP]
sts_t = 28.8;     // 몸체 두께, 출력면~아랫면 [STEP]
sts_h = 31.8;     // 두께 + 위아래 축 테두리(각 1.5mm) [STEP]
sts_shaft_x   = 12.5;  // 몸체 가운데 → 출력축 [STEP]
sts_collar_d  = 22;    // 축 테두리 지름 (면에서 1.5mm 튀어나옴) [STEP]
sts_horn_d    = 20;    // 혼 지름 (출력·보조 같음) [STEP]
sts_horn_z0   = 16.2;  // 몸체 가운데 → 혼 아랫면 [STEP]
sts_horn_z1   = 18.7;  // 몸체 가운데 → 혼 윗면 [STEP]
sts_horn_sq   = 9.8;   // 혼 나사 4개 정사각 간격 [STEP]
sts_horn_screw_hole = m3_hole; // 혼 구멍 Ø2.5 = M3 탭 구멍으로 추정 [STEP+추정] 실물 확인
sts_horn_center_d = 7; // 혼 가운데 나사 머리 자리 [가정]
sts_idler_boss_d = 6;  // 아랫면 보조축 지름 [STEP]
sts_idler_boss_h = 3.9; // 아랫면에서 튀어나온 길이 [STEP]
// 케이스 나사 구멍 (몸체 좌표 x, y). 출력면과 아랫면 위치가 다름 [STEP]
sts_case_holes_top = [[4.2, 10.2], [4.2, -10.2], [-16.5, 10.2], [-16.5, -10.2]];
sts_case_holes_bot = [[4.2, 10.2], [4.2, -10.2], [-20.3, 10.2], [-20.3, -10.2]];
sts_case_screw_hole = m2_hole; // 동봉 M2 나사 관통 구멍
// 아랫면 커넥터 2개 (3핀): 중심 x, y 범위, 튀어나온 길이 [STEP]
sts_conn_x = -1.6;
sts_conn_y = 9;        // ±
sts_conn_h = 5;
sts_conn_w = 6;        // x 방향 폭 [가정]

// ---------- 조립 모델 (assembly.scad) ----------
// 좌표: ROS base_link 기준. 원점 = 바퀴 축 가운데 바닥, x 앞, y 왼쪽, z 위. 단위 mm.

// 터틀봇3 와플 파이 (11/25 하체로 확정)
// 위치는 TB3 waffle_pi URDF 기준: 차체 상자 266x266 중심 x=-64, 라이다(base_scan) x=-64 z=122+10
tb_body_l    = 266;   // 차체 앞뒤 [확정] URDF collision box
tb_body_w    = 266;   // 차체 좌우 [확정]
tb_body_cx   = -64;   // 차체 중심 x [확정]
tb_body_z0   = 10;    // 차체 바닥 높이 [가정]
tb_top_z     = 104;   // 윗판 윗면 높이 [가정] URDF 상자 높이 94 + 10. Onshape CAD로 확인
tb_wheel_r   = 33;    // 바퀴 반지름 [확정]
tb_wheel_y   = 144;   // 바퀴 중심 좌우 거리 (간격 288mm) [확정]
tb_wheel_w   = 18;    // 바퀴 폭 [가정]
tb_caster_x  = -177;  // 뒤 캐스터 x [확정] (계획 페이지 11/25)
tb_caster_y  = 100;   // 뒤 캐스터 좌우 거리 [가정] Onshape CAD로 확인
tb_lidar_x   = -64;   // 라이다 중심 x [확정]
tb_lidar_d   = 70;    // 라이다 지름 [가정]
tb_lidar_top = 141;   // 라이다 윗면 높이 = 와플 파이 전체 높이 [확정]
tb_lidar_scan_z = 132; // 레이저 높이 [확정]
tb_mass      = 1800;  // 와플 파이 무게 g [확정]

// 상체 층 (TB3 와플 플레이트 2장 = 1층)
layer_shift = -15;    // 층 전체를 라이다보다 뒤로 (머리·목이 앞에 있어 상체 무게중심이 앞으로 쏠림을 보정) [결정 12/03]
layer_cx   = tb_lidar_x + layer_shift;
// 한 층 = 2장을 긴 변끼리 이음. 긴 변은 좌우(y), 이은 방향은 앞뒤(x)
// 아래 두 값은 장비를 올릴 수 있는 평평한 면 (가장자리 귀 제외). 바깥은 약 138 x 138mm
layer_l    = 128;     // 앞뒤: 몸체 64mm x 2장 [도면 근사]
layer_w    = 123;     // 좌우: 귀 구멍 간격 128 - 귀 반쪽 [도면 근사]
layer_out  = 137.6;   // 귀 포함 바깥 크기 (그림용) [도면]
layer_t    = waffle_thick;
plate_tab_out    = 4.75;      // 층 앞뒤 끝 판 귀가 몸체 밖으로 나온 길이 [도면 근사]
plate_tab_ys     = [12, 24];  // 앞뒤 끝 판 귀 |y| [도면 근사]
plate_tab_hole_x = 2.4;       // 판 몸체 끝 → 귀 M3 구멍 중심 [가정] 실물 확인
layer_gaps = [45, 35, 45, 35]; // 아래층 윗면 → 이 층 바닥 간격 = 플레이트 서포트 길이 (TB3 키트: M3x35, M3x45). 첫 값은 와플 파이 윗판에서 [가정: 서포트 길이 = 판 사이 틈]
support_d  = 7;       // TB3 플레이트 서포트 굵기 [가정]
support_inset = 6;    // 층 앞뒤 끝에서 서포트 중심까지 [가정]
support_y  = waffle_tab_span / 2; // 서포트는 좌우 가장자리 귀 구멍에 [가정]
plate_mass = 45;      // 와플 플레이트 1장 g (판매처: 8장 + 나사 0.40kg)
support_mass = 4;     // 서포트 1개 g [가정]

// 장비 외형 (오린·D435·STS3215는 위 값 사용)
mt65_size   = [71, 105, 32];   // 보조배터리 Morui MT-65 [확정]
lb012_size  = [88, 35, 26];    // 서보용 배터리 LB-012 [확정]
hub_size    = [72.2, 44.8, 27.6];  // Waveshare USB3.2-Gen1-HUB-4U 몸체 [길이, 폭(포트 줄이 있는 긴 변 사이), 두께] [도면] 판매처 개요 치수
hub_ear     = [86, 2.1];       // 귀(벽걸이 날개) 포함 전체 길이, 귀 두께 (붙이는 면과 같은 평면) [도면]
hub_slot    = [10, 3.6, 24.4, 3.5];   // 귀 긴 홈 [길이(폭 방향), 귀 끝 → 홈 가운데, 두 홈 가운데 간격, 홈 폭] [도면 근사: 간격·폭은 그림에서 읽음]
// 포트: 한 긴 변 = PWR LED·DC 잭·USB(업스트림)·DC 7~36V 나사 단자, 반대 긴 변 = USB1~4 (다운스트림) [도면]
adapter_size = [42, 33, 12];   // 서보 어댑터 [확정] 높이는 [가정]
nucleo_size = [82.5, 70, 20];  // Nucleo-F411RE + MPU-6050 [확정] 높이는 [가정]
mpr121_size = [30, 25, 3];     // MPR121 알리 범용 보드 V12 [가정] 두께는 헤더 없이 (선 직접 납땜, 이슈 #11)
speaker_size = [44.6, 49.6, 22]; // 스피커 Seeed Mono Enclosed 4R 5W: 폭 x 높이 x 깊이 (귀 제외) [도면] Seeed 데이터시트 Hardware Overview
// 스피커 귀 2개는 높이 방향 위아래. 소리는 앞면(콘), 케이블은 아래 귀 옆에서 나옴 (150mm, JST 2핀)
spk_ear_pitch = 57.5;  // 귀 구멍 간격 [도면]
spk_ear_hole  = 3.5;   // 귀 구멍 지름 [도면]
spk_ear_len   = 65.5;  // 귀 포함 높이 [도면]
spk_ear_x     = [-7.0, -3.2];  // 귀가 있는 깊이 (앞면에서 뒤로, 3.8 두께) [도면 해석, 실측]
spk_cable_len = 150;   // [도면]
xvf_case_d  = 116.7;   // XVF3800 케이스 지름 (아랫판 바깥) [Seeed STEP 1-down.stp]. 판매처 102x102x10은 틀림
xvf_case_h  = 17.0;    // 케이스 높이: 아랫판 바닥(고무발 뺌) → 위 케이스 윗면 [Seeed STEP 1-down/1-up]
xvf_size    = [xvf_case_d, xvf_case_d, xvf_case_h];   // 조립 상자
xvf_jst     = [-43.65, 13.7];  // 스피커 JST(PH 2핀, 보드 아랫면에 세움) 위치 [STEP x, z] (케이스 가운데 기준) [Seeed 보드 STEP]
xvf_mount_h = 6;       // 18b 스페이서 높이: 케이스 바닥 → 4층 윗면 (JST 선이 바닥 구멍에서 옆으로 꺾여 나감)
// 보드 구멍 4개 66 x 66 정사각, USB-C·3.5mm 잭은 가장자리 한 곳에 모여 있음 [도면]. 마이크 구멍은 로고가 있는 면 [위키]
screen_size = [106.1, 67.8, 8.8]; // ESP32-S3-Touch-LCD-4.3 유리 외곽 x 높이 x 전체 두께 [도면]
// 화면 보드 상세: Waveshare 문서 docs.waveshare.com/ESP32-S3-Touch-LCD-4.3 치수도 (터치판). [도면] = 이 그림
screen_active   = [95.54, 54.36]; // 표시 영역 [도면]
screen_act_off  = [5.33, 9.09];   // 표시 영역 ↔ 유리 끝: 앞에서 봐서 오른쪽, 아래 [도면]
screen_glass_t  = 4.0;            // 유리 + LCD 두께 [도면]
screen_pcb      = [106, 68];      // 뒤 PCB 외곽 [도면]
screen_pcb_t    = 1.6;            // PCB 두께 [가정]
screen_holes    = [98, 60];       // PCB 고정 구멍 4개 간격 (끝에서 4mm) [도면] 구멍 지름은 M2.5로 가정
// 커넥터: 앞에서 봐서 오른쪽 끝 USB-C 2개(위에서 12.93, 32.90), 왼쪽 끝 HY2.0 단자들, 위쪽 끝 TF 카드, 아래쪽 노란 단자 [도면]
// 머리 크기는 parts/06_head_frame.scad에서 계산 (head_x_front 등)
arm_len     = 110;    // 어깨 2축에서 팔 끝까지 [가정] 팀 결정 전
arm_size    = [30, 10];        // 팔 단면 (앞뒤, 두께) [가정]
sts_shaft_off = sts_l / 2 - sts_shaft_x;  // 서보 몸체 끝에서 출력축까지 = 10.2 [STEP]
horn_t      = 4;      // 혼 + 브래킷 두께 [가정]
// 어깨 (05). 1축(앞뒤로 흔듦, 축 y) 서보 2개는 3층에 눕혀 출력면이 바깥을 보게, 2축(옆으로 벌림, 축 x)은 판 바깥에 세움
sh_base_t    = 3;      // 05a 받침 바닥 두께 (1축 서보가 이만큼 뜸)
sh_slot_len  = 12;     // 05a 안쪽 날개 M3 긴 홈 (y 방향). 와플 격자(12mm) 위상과 상관없이 구멍 하나에 걸림
// 1축 서보 몸체 가운데 |y|: 가운데 틈 3 + 날개 볼트 홈 + 볼 3 + 여유 + 몸체 반. 아랫면 커넥터 플러그·케이블 꺾임에 안쪽 면에서 13mm 이상 [가정]
sh_pitch_y   = 1.5 + 2 + sh_slot_len + 3.5 + 3 + 0.3 + sts_t / 2;
// 2축 서보 안쪽 면 |y|: 판 귀 바깥(layer_out/2) + 1 + 05b 벽 3 + 여유. 이보다 안쪽이면 어깨가 앞뒤로 돌 때 3·4층 판에 닿음
sh_lift_y_in = layer_out / 2 + 1 + 3 + 0.3;
sh_lift_dz   = -20;    // 1축 축 → 2축 축 높이 차 (2축 축이 아래, 팔이 그 아래로 매달림)

// 무게 g
m_mt65 = 335;  m_lb012 = 106;  m_orin = 250;  m_hub = 110;  m_adapter = 15;  // 오린·허브 [가정]
m_nucleo = 45; m_mpr121 = 5;   m_speaker = 60; m_xvf = 120;  m_screen = 70;  // 스피커·XVF·화면 [가정]
m_d435 = 72;   m_sts = 55;     m_wires = 150;  m_power_misc = 40;           // 서보 55g [확정], 배선 [가정]
m_head_frame = 80; m_neck_bracket = 40; m_shoulder_bracket = 40; m_arm = 30; // 출력 부품 [가정]
m_orin_spacer = 30; m_shoulder_cradle = 20; m_spk_bracket = 20; m_mic_spacer = 4; m_hub_holder = 25; m_front_cover = 95; m_cover_anchor = 3; m_body_sheet = 85; m_sheet_clip = 4; m_head_sheet = 25; m_battery_clip = 6; m_board_stand = 6; m_adapter_mount = 12; m_power_holder = 8; m_nucleo_tray = 15;   // 시트: PP 1mm 0.9g/cm3 x 485x153 - 구멍 [가정]

// 판정 기준 (계획 페이지)
tip_min_deg       = 15;   // 넘어가는 각도 최소
mic_speaker_min   = 100;  // 마이크·스피커 거리
arm_plate_min     = 20;   // 팔 끝과 와플 파이 윗판 최소 틈
