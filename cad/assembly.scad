// 모비 전체 조립 (출력하지 않음, 배치·간섭·무게중심 확인용)
// 열기: OpenSCAD에서 F5. 계산 결과는 콘솔(ECHO)에 나온다.
// 좌표: ROS base_link. 원점 = 바퀴 축 가운데 바닥, x 앞, y 왼쪽, z 위. 단위 mm.
//
// 장비는 아래 items 목록의 상자로 놓는다. 위치를 바꾸려면 목록의 숫자만 고친다.
// 치수·무게는 params.scad. [가정] 값이 많으니 실측·CAD 확인 후 고친다.
include <params.scad>
use <lib/dummies.scad>
use <parts/01_orin_spacer.scad>
use <parts/03_neck_pan_base.scad>
use <parts/04_neck_tilt_bracket.scad>
use <parts/05_shoulder.scad>
use <parts/06_head_frame.scad>
use <parts/07_arm.scad>
use <parts/08_mic_speaker.scad>
use <parts/09_hub_holder.scad>
use <parts/10_front_cover.scad>
use <parts/11_body_sheet.scad>
use <parts/12_head_sheet.scad>
use <parts/13_battery_clip.scad>
use <parts/14_board_stand.scad>
use <parts/15_nucleo_tray.scad>
use <parts/16_adapter_mount.scad>
use <parts/17_power_holder.scad>
use <parts/18_mic_case.scad>

show_items = true;   // 장비 상자
show_tb    = true;   // 와플 파이
show_parts = true;
show_sheet = true;   // 11 몸통 시트 (끄면 속이 보임)   // 다 그린 출력 부품은 상자 대신 실제 모양 (목, 머리 프레임)
show_vendor = false;  // XVF3800 케이스를 Seeed 원본 모양으로 (cad/vendor/ 필요: python cad/tools/fetch_xvf_case.py). 끄면 원통
nod = 0;             // 고개 숙임 각도 (그림만. 아래로 +). 계산은 아래 "끄덕임 범위"
pitch = 0;           // 어깨 1축 각도 (그림만. 팔을 앞으로 +)
abd = 0;             // 어깨 2축 각도 (그림만. 팔을 바깥으로 벌림 +)

// ---------- 층 높이 ----------
function layer_bot(i) = i == 1 ? tb_top_z + layer_gaps[0] : layer_top(i - 1) + layer_gaps[i - 1];
function layer_top(i) = layer_bot(i) + layer_t;
n_layers = len(layer_gaps);
xf = layer_cx + layer_l / 2;   // 층 앞 끝
xb = layer_cx - layer_l / 2;   // 층 뒤 끝
gap = 2;                       // 장비 사이 기본 틈

// ---------- 항목 ----------
// [이름, 최소 모서리, 크기, 무게 g, 색, 그룹, 껍데기 여부, 층 번호(0=층 밖)]
// 그룹 "virtual": 그리지 않고 간섭 검사도 안 함 (무게만)
// 껍데기(머리 등): 같은 그룹 안 항목과의 겹침은 정상으로 본다
function B(name, cxy, z0, s, m, col, layer = 0, group = "", shell = false) =
    [name, [cxy[0] - s[0] / 2, cxy[1] - s[1] / 2, z0], s, m, col, group, shell, layer];

// 어깨 (부품 05): 1축 서보 2개는 3층에 눕혀(축 ±y, 출력면 바깥) 05a 받침에, 2축 서보는 판 귀 바깥에 세워(축 x) 05b 브래킷에
// 1축 서보는 눕힘 (3층 틈 35mm에 세우면 45.4mm라 안 들어감). 출력축은 뒤쪽 끝
shoulder_x = xb + gap + nucleo_size[1] + gap + sts_l / 2;   // 서보 몸체 중심, Nucleo 바로 앞
shoulder_ax = shoulder_x - sts_shaft_x;                      // 1축 출력축 x (팔이 달리는 앞뒤 위치)
shoulder_z = layer_top(3) + sh_base_t + sts_w / 2;           // 1축 출력축 높이
lift_y     = shoulder_lift_axis()[1];                        // 2축 서보 가운데 |y|
lift_z     = shoulder_z + shoulder_lift_axis()[0];           // 2축 출력축 높이
arm_y      = lift_y;
// 부품 상자 [최소 모서리, 크기]를 조립 위치로 옮김. s = -1이면 y 거울 (R)
function place(box, o, s) = [[o[0] + box[0][0], s > 0 ? o[1] + box[0][1] : -o[1] - box[0][1] - box[1][1], o[2] + box[0][2]], box[1]];
function BX(name, pb, m, col, layer = 0, group = "", shell = false) = [name, pb[0], pb[1], m, col, group, shell, layer];
// 목: 맨 위층 앞쪽. 좌우 서보(축 z) 위에 끄덕임 서보(축 y)
// 03 받침은 서보 길이 방향을 좌우(y)로 돌려 놓는다. 04 브래킷은 끄덕임 서보를 앞뒤(x)로 눕힘
pan_box    = neck_pan_box();                         // 03 받침 (부품 좌표)
neck_x     = xf - pan_box[1][1] / 2;                 // 좌우 축 x: 받침 앞면 = 층 앞 끝
mic_r      = mic_case_r();                           // XVF3800 케이스 반지름 (18 아랫판)
mic_cx     = neck_x - pan_box[1][1] / 2 - gap - mic_r;  // 마이크는 목 받침 바로 뒤 (판 뒤로 조금 나옴)
mic_x0     = mic_cx - xvf_size[0] / 2;
// 스피커: 2층 앞 끝 바깥에 앞을 보게 세움 (08a). 몸체 높이 49.6이 층 틈 45에 안 들어감
spk_front  = xf + spk_front_from_edge();
osp        = orin_spacer_size();                 // 01 스페이서 [긴 쪽(로봇 y), 짧은 쪽(로봇 x), 바닥 두께]
hub_o      = [xb, 0, layer_top(1)];               // 09 좌표 원점: 1층 뒤 끝 · 1층 윗면
spk_cz     = layer_top(2) + spk_cz_above_l2();
neck_z0    = layer_top(4);
tilt_z0    = neck_z0 + neck_pan_top();               // 04 브래킷 바닥 = 좌우 서보 혼 윗면
tilt_ax_z  = tilt_z0 + neck_tilt_axis_z();           // 끄덕임 축 높이
tilt_box   = neck_tilt_box();
// 머리: 06 머리 프레임 좌표(끄덕임 축 원점)를 그대로 옮김
head_o     = [neck_x, 0, tilt_ax_z];
head_zr    = head_z_range();
function head_item(name, box, m, col, shell = false) = B(name, [head_o[0] + box[0][0] + box[1][0] / 2, head_o[1] + box[0][1] + box[1][1] / 2], head_o[2] + box[0][2], box[1], m, col, 0, "head", shell);

supports = [for (i = [1 : n_layers], sx = [-1, 1], sy = [-1, 1])
    let(z0 = i == 1 ? tb_top_z : layer_top(i - 1))
    B(str("서포트 ", i, "층"), [layer_cx + sx * (layer_l / 2 - support_inset), sy * support_y],
      z0, [support_d, support_d, layer_bot(i) - z0], support_mass, "gold")];

plates = [for (i = [1 : n_layers])
    B(str("와플 플레이트 ", i, "층"), [layer_cx, 0], layer_bot(i), [layer_l, layer_w, layer_t], 2 * plate_mass, "lightsteelblue")];

items = concat(plates, supports, [
    // 하체
    B("와플 파이 차체", [tb_body_cx, 0], tb_body_z0, [tb_body_l, tb_body_w, tb_top_z - tb_body_z0], tb_mass, "dimgray", 0, "tb"),
    B("라이다", [tb_lidar_x, 0], tb_top_z, [tb_lidar_d, tb_lidar_d, tb_lidar_top - tb_top_z], 0, "orange", 0, "tb"),
    // 1층: 전원 (무거운 것은 뒤로). 배터리 2개 모두 1층
    B("보조배터리 MT-65", [xb + gap + mt65_size[0] / 2, 0], layer_top(1), mt65_size, m_mt65, "royalblue", 1),
    B("서보 배터리 LB-012", [xb + 2 * gap + mt65_size[0] + lb012_size[1] / 2, 0], layer_top(1),
      [lb012_size[1], lb012_size[0], lb012_size[2]], m_lb012, "purple", 1),
    // 13 배터리 클립 (판 옆 끝에 C자로 끼움, 벨크로 끈). 상자 3개로 근사
    for (i = [0, 1], s = [-1, 1], b = bclip_boxes(bclip_yin()[i]))
        BX(str("13 배터리 클립 ", i == 0 ? "MT" : "LB", s > 0 ? " L" : " R"), place(b, [bclip_x(xb)[i], 0, layer_top(1)], s), m_battery_clip / 3, "khaki", 0, "배터리클립"),
    // 퓨즈·WAGO: 17 홀더 (1층 앞 끝, 앞 판 귀 |y| 12에 M3). 스위치는 11 시트 뒤쪽
    BX("WAGO 221-413 x2", place(wago_box(), [xf, 0, layer_top(1)], 1), 25, "orange", 1, "전원"),
    BX("인라인 퓨즈 홀더", place(fuse_box(), [xf, 0, layer_top(1)], 1), m_power_misc - 25, "red", 1, "전원"),
    BX("17 전원 분기 홀더", place(power_holder_box(), [xf, 0, layer_top(1)], 1), m_power_holder, "khaki", 1, "전원", true),
    BX("17 홀더 날개", place(power_flange_box(), [xf, 0, layer_top(1)], 1), 0, "khaki", 0, "전원"),
    // 허브: 층에 자리가 없어 1층 뒤 끝 바깥에 세워 매닮 (09 거치대, 판 귀 M3)
    BX("USB 허브 HUB-4U", place(hub_box(), hub_o, 1), m_hub, "silver", 0, "허브"),
    BX("09 USB 허브 거치대", place(hub_holder_box(), hub_o, 1), m_hub_holder, "khaki", 0, "허브", true),
    // 2층: 오린(뒤), 서보 어댑터·MPR121(세움), 스피커(앞, 앞을 보게 세움)
    B("오린 + 스페이서", [xb + gap + osp[1] / 2, 0], layer_top(2), [osp[1], osp[0], osp[2] + orin_h], m_orin + m_orin_spacer, "darkgreen", 2),
    B("오린 팬 위 빈 공간", [xb + gap + osp[1] / 2, 0], layer_top(2) + osp[2] + orin_h, [orin_w, orin_l, orin_fan_clear], 0, [1, 0, 0, 0.15], 2),
    // MPR121: 14 받침의 홈 기둥에 세워 꽂음 (오린 스페이서와 08a 발 가로대 사이)
    BX("MPR121 (세움)", place(board_boxes()[0], [xf, 0, layer_top(2)], 1), m_mpr121, "teal", 2),
    for (b = stand_boxes()) BX("14 MPR121 세움 받침", place(b, [xf, 0, layer_top(2)], 1), m_board_stand / len(stand_boxes()), "khaki", 0, "스피커", true),
    // 서보 어댑터: 3층 뒤 끝 바깥에 세워 담 (16 거치판, 3층 판 귀 M3). 커넥터 때문에 14에서 옮김 (이슈 #11)
    BX("서보 어댑터", place(adapter_box(), [xb, 0, layer_top(3)], 1), m_adapter, "teal", 0, "어댑터"),
    BX("16 서보 어댑터 거치판", place(adapter_mount_box(), [xb, 0, layer_top(3)], 1), m_adapter_mount, "khaki", 0, "어댑터", true),
    B("스피커", [spk_front - speaker_size[2] / 2, 0], spk_cz - speaker_size[1] / 2, [speaker_size[2], speaker_size[0], speaker_size[1]], m_speaker, "black", 0, "스피커"),
    BX("08a 스피커 받침 앞", place(spk_bracket_boxes()[0], [spk_front, 0, spk_cz], 1), m_spk_bracket * 0.7, "khaki", 0, "스피커", true),
    BX("08a 스피커 받침 발", place(spk_bracket_boxes()[1], [spk_front, 0, spk_cz], 1), m_spk_bracket * 0.3, "khaki", 2, "스피커", true),
    // 3층: Nucleo(뒤), 어깨 1축 서보 2개(눕힘, 등 맞댐)
    B("Nucleo + MPU-6050", [xb + gap + nucleo_size[1] / 2, 0], layer_top(3) + nucleo_z0(), [nucleo_size[1], nucleo_size[0], nucleo_size[2]], m_nucleo, "white", 3, "nucleo"),
    BX("15 Nucleo 받침", place(nucleo_tray_box(), [xb, 0, layer_top(3)], 1), m_nucleo_tray, "khaki", 3, "nucleo", true),   // 껍데기: 기둥 위 보드와 겹침은 정상
    // 어깨 (부품 05, 그림은 show_parts). 껍데기 부품 안의 서보는 같은 그룹
    for (s = [-1, 1]) let(g = s > 0 ? "어깨 L" : "어깨 R", n = s > 0 ? " L" : " R") each [
        B(str("어깨 1축 서보", n), [shoulder_x, s * sh_pitch_y], layer_top(3) + sh_base_t, [sts_l, sts_h, sts_w], m_sts, "black", 3, g),
        BX(str("05a 어깨 받침", n), place(shoulder_cradle_box(), [shoulder_x, sh_pitch_y, shoulder_z], s), m_shoulder_cradle, "khaki", 3, g, true),
        BX(str("05b 어깨 2축 브래킷", n), place(shoulder_lift_box(), [shoulder_ax, 0, shoulder_z], s), m_shoulder_bracket, "khaki", 0, g, true),
        B(str("어깨 2축 서보", n), [shoulder_ax, s * lift_y], lift_z + sts_shaft_x - sts_l / 2, [sts_h, sts_w, sts_l], m_sts, "black", 0, g),
        // 07 팔: 2축 출력·보조 혼에 U자로 붙어 아래로 (안의 2축 서보와 겹침은 정상)
        BX(str("07 팔", n), place(arm_box(), [shoulder_ax, lift_y, lift_z], s), m_arm, "khaki", 0, g, true),
    ],
    // 4층(맨 위): 마이크(뒤), 목(앞)
    B("마이크 XVF3800", [mic_cx, 0], layer_top(4) + mic_case_z0(), xvf_size, m_xvf, "dimgray", 0, "마이크"),   // 케이스가 판 뒤로 나옴 (의도)
    for (p = mic_mount_pts()) B("18b 마이크 스페이서", [mic_cx + p[0], p[1]], layer_top(4), [10, 10, mic_case_z0()], m_mic_spacer / 4, "khaki", 0, "마이크"),
    // 목 (부품 03·04, 그림은 show_parts)
    B("03 목 좌우 받침", [neck_x, pan_box[0][0] + pan_box[1][0] / 2], neck_z0, [pan_box[1][1], pan_box[1][0], pan_box[1][2]], 25, "khaki", 4, "neck", true),   // 껍데기: 안의 서보와 겹침은 정상
    B("목 좌우 서보", [neck_x, -sts_shaft_x], neck_z0 + neck_pan_servo_z(), [sts_w, sts_l, neck_pan_top() - neck_pan_servo_z()], m_sts, "black", 0, "neck"),
    // 머리 (껍데기 안의 항목은 그룹 head)
    B("04 목 끄덕임 브래킷", [neck_x + tilt_box[0][0] + tilt_box[1][0] / 2, 0], tilt_z0, [tilt_box[1][0], tilt_box[1][1], tilt_box[1][2]], m_neck_bracket, "khaki", 0, "head", true),
    B("목 끄덕임 서보", [neck_x - sts_shaft_x, 0], tilt_ax_z - sts_w / 2, [sts_l, 2 * sts_horn_z1, sts_w], m_sts, "black", 0, "head"),
    head_item("06 머리 프레임", [[head_x_back(), -head_half_w(), head_zr[0]], [head_x_front() - head_x_back(), 2 * head_half_w(), head_zr[1] - head_zr[0]]],
              m_head_frame, [1, 1, 1, 0.25], true),
    head_item("화면", head_screen_box(), m_screen, "navy"),
    for (b = head_sheet_boxes()) head_item("12 머리 뒤 시트", b, m_head_sheet / len(head_sheet_boxes()), [1, 1, 1, 0.3], true),
    head_item("D435", head_cam_box(), m_d435, "dimgray"),
    // 10 앞면 커버 (판 근사 상자들, 그림은 show_parts) + 10b 받침 + 나사 기둥
    for (b = cover_boxes()) BX("10 앞면 커버", [[xf + b[0][0], b[0][1], b[0][2]], b[1]], m_front_cover * b[2], "khaki", 0, "커버", true),
    for (b = cover_boss_boxes()) BX("10 커버 나사 기둥", [[xf + b[0][0], b[0][1], b[0][2]], b[1]], 0, "khaki", 0, "커버"),
    for (b = cover_anchor_boxes()) BX("10b 커버 받침", [[xf + b[0][0], b[0][1], b[0][2]], b[1]], m_cover_anchor, "khaki", 0, "커버"),
    // 11 몸통 시트 (옆·뒤, 상자 근사: 옆은 어깨 홈 앞·뒤·아래) + 11b 클립 (블록만)
    for (b = sheet_boxes()) BX("11 몸통 시트", b, m_body_sheet / len(sheet_boxes()), [1, 1, 1, 0.3], 0, "시트", true),
    for (b = clip_boxes()) BX("11b 시트 클립", b, m_sheet_clip, "khaki", 0, "시트"),
    // 배선 (무게만)
    B("배선", [layer_cx, 0], layer_top(1), [1, 1, layer_bot(3) - layer_top(1)], m_wires, "red", 0, "virtual"),
]);

// 문자열 s에 p가 들어 있나 (search()는 글자 하나씩 찾아서 "08"이면 0이나 8만 있어도 참이 됨)
function has_at(s, p, i) = len([for (j = [0 : len(p) - 1]) if (s[i + j] == p[j]) 1]) == len(p);
function contains(s, p) = len(s) >= len(p) && len([for (i = [0 : len(s) - len(p)]) if (has_at(s, p, i)) i]) > 0;

// ---------- 그리기 ----------
if (show_tb) dummy_waffle_pi();
if (show_items)
    for (it = items) if (it[5] != "virtual" && it[5] != "tb" && !(show_parts && (it[5] == "neck" || contains(it[5], "어깨") || contains(it[0], "08") || it[0] == "09 USB 허브 거치대" || it[5] == "배터리클립" || it[0] == "14 MPR121 세움 받침" || it[0] == "16 서보 어댑터 거치판" || contains(it[0], "17 ") || it[0] == "15 Nucleo 받침" || it[5] == "커버" || it[5] == "시트" || it[0] == "마이크 XVF3800" || contains(it[0], "18b") || (it[5] == "head" && (contains(it[0], "목") || it[0] == "06 머리 프레임" || it[0] == "12 머리 뒤 시트" || it[0] == "화면" || it[0] == "D435")))))
        color(it[4], it[6] ? 0.25 : undef) translate(it[1]) cube(it[2]);
if (show_parts) {
    if (show_sheet) color("white", 0.35) sheet_3d();
    color("khaki") for (cl = clips_list()) clip_placed(cl);
    translate([0, 0, layer_top(1)]) color("khaki") battery_clips_assembled(xb);
    translate([xf, 0, layer_top(2)]) color("khaki") board_stand();
    translate([xb, 0, layer_top(3)]) color("khaki") nucleo_tray();
    translate([xb, 0, layer_top(3)]) color("khaki") adapter_mount();
    translate([xf, 0, layer_top(1)]) color("khaki") power_holder();
    translate([xf, 0, 0]) { color("khaki", 0.5) front_cover(); color("khaki") cover_anchors_assembled(); }
    translate(hub_o) color("khaki") hub_holder();
    translate([spk_front, 0, spk_cz]) color("khaki") spk_bracket();
    translate([mic_cx, 0, layer_top(4)]) {
        if (show_vendor) mic_case_assembled(); else mic_case_simple();
    }
    for (s = [-1, 1]) mirror([0, s > 0 ? 0 : 1, 0]) {
        translate([shoulder_x, sh_pitch_y, shoulder_z]) {
            color("khaki") shoulder_cradle();
            rotate([0, 0, 180]) rotate([90, 0, 0]) dummy_sts3215_full();
        }
        translate([shoulder_ax, 0, shoulder_z]) rotate([0, -pitch, 0]) {
            color("khaki") shoulder_lift_bracket();
            translate([0, lift_y, shoulder_lift_axis()[0] + sts_shaft_x]) rotate([0, 90, 0]) dummy_sts3215_full();
            translate([0, lift_y, shoulder_lift_axis()[0]]) rotate([abd, 0, 0]) color("khaki") arm();
        }
    }
    translate([neck_x, 0, neck_z0]) rotate([0, 0, 90]) {
        color("khaki") neck_pan_base();
        translate([-sts_shaft_x, 0, neck_pan_servo_z() + sts_t / 2]) dummy_sts3215_full(idler = false);
    }
    translate([neck_x, 0, tilt_z0]) {
        color("khaki") neck_tilt_bracket();
        translate([-sts_shaft_x, 0, neck_tilt_axis_z()]) rotate([90, 0, 0]) dummy_sts3215_full();
    }
    translate(head_o) rotate([0, nod, 0]) {
        color("khaki") head_frame_assembled();
        if (show_sheet) color("white", 0.35) head_sheet_3d();
        color("navy") translate(head_screen_box()[0]) cube(head_screen_box()[1]);
        color("dimgray") translate(head_cam_box()[0]) cube(head_cam_box()[1]);
    }
}

// ---------- 계산 ----------
function sum(v, i = 0) = i >= len(v) ? 0 : v[i] + sum(v, i + 1);
function vsum(v, i = 0) = i >= len(v) ? [0, 0, 0] : v[i] + vsum(v, i + 1);
function center(it) = it[1] + it[2] / 2;
function top(it) = it[1][2] + it[2][2];

// 무게중심
function com(list) = vsum([for (it = list) it[3] * center(it)]) / sum([for (it = list) it[3]]);
upper = [for (it = items) if (it[5] != "tb") it];
c_all = com(items);
c_up  = com(upper);
m_all = sum([for (it = items) it[3]]);
m_up  = sum([for (it = upper) it[3]]);

// 넘어가는 각도: 무게중심에서 지지 다각형 변까지 수평 거리 / 높이
function dist_line(p, a, b) = abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / norm(b - a);
W1 = [0, tb_wheel_y];  W2 = [0, -tb_wheel_y];
C1 = [tb_caster_x, tb_caster_y];  C2 = [tb_caster_x, -tb_caster_y];
edges = [["앞 (바퀴 축)", W1, W2], ["뒤 (캐스터)", C1, C2], ["옆 (바퀴-캐스터)", W1, C1]];
p2 = [c_all[0], c_all[1]];
tips = [for (e = edges) [e[0], atan(dist_line(p2, e[1], e[2]) / c_all[2])]];

// 겹침 검사 (상자끼리)
eps = 0.01;
function ov1(a0, as, b0, bs) = a0 < b0 + bs - eps && b0 < a0 + as - eps;
function ov(a, b) = ov1(a[1][0], a[2][0], b[1][0], b[2][0]) && ov1(a[1][1], a[2][1], b[1][1], b[2][1]) && ov1(a[1][2], a[2][2], b[1][2], b[2][2]);
// 머리 프레임 상자는 목 아래쪽과 상자끼리 겹치지만 실제 간섭은 "끄덕임 범위"로 따로 본다
function skip(a, b) = a[5] == "virtual" || b[5] == "virtual" || (a[0] == "06 머리 프레임" && b[5] == "neck") || (b[0] == "06 머리 프레임" && a[5] == "neck") || (a[5] == b[5] && a[5] != "" && (a[5] == "tb" || a[6] || b[6]));
n = len(items);
clashes = [for (i = [0 : n - 2], j = [i + 1 : n - 1]) if (!skip(items[i], items[j]) && ov(items[i], items[j])) str(items[i][0], " ↔ ", items[j][0])];
// 층 밖으로 나간 항목
outside = [for (it = items) if (it[7] > 0 && (it[1][0] < xb - eps || it[1][0] + it[2][0] > xf + eps || abs(it[1][1]) > layer_w / 2 + eps || abs(it[1][1] + it[2][1]) > layer_w / 2 + eps)) it[0]];
// 층 높이 넘침 (다음 층 바닥에 닿음)
too_tall = [for (it = items) if (it[7] > 0 && it[7] < n_layers && top(it) > layer_bot(it[7] + 1) + eps) str(it[0], " (", top(it) - layer_bot(it[7] + 1), "mm)")];

// 라이다 가림: 첫 층 서포트 각도 합
lidar_block = sum([for (sx = [-1, 1], sy = [-1, 1])
    let(r = norm([sx * (layer_l / 2 - support_inset) + layer_cx - tb_lidar_x, sy * support_y]))
    2 * atan(support_d / 2 / r)]);
// 마이크-스피커 거리
function find(name) = [for (it = items) if (it[0] == name) it][0];
mic_spk = norm(center(find("마이크 XVF3800")) - center(find("스피커")));
// 팔 끝과 와플 파이 윗판
arm_clear = find("07 팔 L")[1][2] - tb_top_z;
// 팔을 안으로 접을 때 (2축, L 기준 -y로): 팔 안쪽 점이 층 판(귀 포함 + 1mm)이나 와플 파이 차체에 닿기 전까지
function arm_rot(p, a) = [p[0] * cos(a) - p[1] * sin(a), p[0] * sin(a) + p[1] * cos(a)];   // [y, z], 바깥으로 +a
function arm_hit(a) = len([for (p = arm_inner_pts()) let(q = arm_rot(p, a), y = lift_y + q[0], z = lift_z + q[1])
    if ((z > layer_bot(1) && z < layer_top(n_layers) && y < layer_out / 2 + 1) || (z > sheet_z()[0] && z < sheet_z()[1] && y < sheet_outer_y() + 1) || (z < tb_top_z && y < tb_body_w / 2)) 1]) > 0;
function arm_free_to(a, step, lim) = (abs(a + step) > lim || arm_hit(a + step)) ? a : arm_free_to(a + step, step, lim);
arm_free_in = -arm_free_to(0, -1, 90);
// D435가 하체 앞 모서리를 보려면 숙여야 하는 각도 (깊이 세로 시야 58°의 절반 29°를 뺌)
d = find("D435");
d435_eye = [d[1][0] + d[2][0], d[1][2] + d[2][2] / 2];
edge_angle = atan((d435_eye[1] - tb_top_z) / (tb_body_cx + tb_body_l / 2 - d435_eye[0]));
cover_angle = atan((d435_eye[1] - cover_top()[2]) / (xf + cover_top()[1] - d435_eye[0]));
height = max([for (it = items) top(it)]);

// 끄덕임 범위: 머리 바깥 점들을 축 둘레로 돌려 목 아래쪽 장애물(옆에서 본 사각형, y는 겹친다고 봄)에 닿는지
// 장애물 (끄덕임 축 기준 [x0, x1, z0, z1, |y| 최대]): 좌우 서보 몸체, 그 혼·칼라, 03 받침, 04 브래킷, 맨 위층 판, 마이크
pan_c = neck_z0 + neck_pan_servo_z() + sts_t / 2 - tilt_ax_z;   // 좌우 서보 몸체 가운데 높이
nod_obst = [
    [-sts_w / 2, sts_w / 2, pan_c - sts_t / 2, pan_c + sts_t / 2, sts_shaft_x + sts_l / 2],
    [-sts_collar_d / 2, sts_collar_d / 2, pan_c, pan_c + sts_horn_z1, sts_collar_d / 2],
    [-pan_box[1][1] / 2, pan_box[1][1] / 2, neck_z0 - tilt_ax_z, neck_z0 + pan_box[1][2] - tilt_ax_z, max(abs(pan_box[0][0]), abs(pan_box[0][0] + pan_box[1][0]))],
    [tilt_box[0][0], tilt_box[0][0] + tilt_box[1][0], -neck_tilt_axis_z(), tilt_box[1][2] - neck_tilt_axis_z(), tilt_box[1][1] / 2],
    [xb - head_o[0], xf - head_o[0], -1000, neck_z0 - tilt_ax_z, 1000],
    [mic_cx - mic_r - head_o[0], mic_cx + mic_r - head_o[0], -1000, neck_z0 + mic_case_top() - tilt_ax_z, mic_r],
    [xf + cover_top()[0] - head_o[0], xf + cover_top()[1] - head_o[0], -1000, cover_top()[2] - tilt_ax_z, cover_top()[3]]];
function rot_xz(p, a) = [p[0] * cos(a) + p[1] * sin(a), -p[0] * sin(a) + p[1] * cos(a)];   // 아래로 숙이면 +a
function hit(a) = len([for (p = concat(head_low_pts(), head_sheet_pts()), o = nod_obst) let(q = rot_xz(p, a))
    if (q[0] > o[0] && q[0] < o[1] && q[1] > o[2] && q[1] < o[3] && p[2] < o[4]) 1]) > 0;
function free_to(a, step, lim) = (abs(a + step) > lim || hit(a + step)) ? a : free_to(a + step, step, lim);
nod_free_down = free_to(0, 1, 60);
// 어깨 1축이 돌 때: 05b는 판 귀 안쪽(|y| < 관 끝)에서는 축 둘레 반지름 tube_r 원통만 지난다
tube = shoulder_tube();
sh_gap_lo = shoulder_z - layer_top(3) - tube[0];
sh_gap_hi = layer_bot(4) - shoulder_z - tube[0];
sh_gap_sup = min([for (sx = [-1, 1]) abs(layer_cx + sx * (layer_l / 2 - support_inset) - shoulder_ax)]) - support_d / 2 - tube[0];
nod_free_up   = -free_to(0, -1, 60);

function fmt(v) = round(v * 10) / 10;
echo("========== 모비 조립 결과 ==========");
echo(str("전체 높이 ", fmt(height), "mm, 무게 ", fmt(m_all / 1000), "kg (상체 ", fmt(m_up / 1000), "kg)"));
echo(str("무게중심 전체 x=", fmt(c_all[0]), " y=", fmt(c_all[1]), " z=", fmt(c_all[2]), " / 상체 x=", fmt(c_up[0]), " z=", fmt(c_up[2]),
         " (라이다 x=", tb_lidar_x, ", 지지 범위 가운데 x=", tb_caster_x / 2, ")"));
for (t = tips) echo(str("넘어가는 각도 ", t[0], ": ", fmt(t[1]), "°", t[1] < tip_min_deg ? "  ← 기준 미달" : ""));
echo(str("마이크-스피커 거리 ", fmt(mic_spk), "mm", mic_spk < mic_speaker_min ? "  ← 기준 미달" : ""));
echo(str("팔 끝-와플 파이 윗판 틈 ", fmt(arm_clear), "mm", arm_clear < arm_plate_min ? "  ← 기준 미달" : ""));
echo(str("팔 안으로 접기 (2축): ", arm_free_in, "°까지 안 닿음 (몸통 시트 +1mm, 층 판 귀 +1mm, 와플 파이 차체). 바깥으로는 90°까지 막는 것 없음 (가로대가 05b 볼에 닿는 건 120° 넘어서)"));
echo(str("라이다를 가리는 첫 층 서포트 각도 합 ", fmt(lidar_block), "°"));
echo(str("D435: 하체 앞 모서리는 아래 ", fmt(edge_angle), "° → 고개를 ", fmt(edge_angle - 29), "° 넘게 숙이면 화면 아래에 보임 / 앞면 커버 위 모서리는 아래 ", fmt(cover_angle), "° → ", fmt(cover_angle - 29), "° 넘게 숙이면 보임"));
echo(str("어깨 1축이 돌 때: 05b 관(반지름 ", tube[0], ")과 3층 판 ", fmt(sh_gap_lo), "mm, 4층 판 ", fmt(sh_gap_hi), "mm, 층 서포트 ", fmt(sh_gap_sup), "mm",
         min(sh_gap_lo, sh_gap_hi, sh_gap_sup) < 1 ? "  ← 1mm 미만" : "", " / 관 밖 부분은 |y| ", fmt(tube[2]), " (판 귀 ", layer_out / 2, ")"));
echo(str("끄덕임: 아래로 ", nod_free_down, "°, 위로 ", nod_free_up, "°까지 안 닿음 (목표 아래 ", head_nod()[1], "°, 위 ", head_nod()[0], "°, 60° 넘으면 60)",
         nod_free_down < head_nod()[1] || nod_free_up < head_nod()[0] ? "  ← 목표 미달" : ""));
echo(str("층 높이 ", [for (i = [1 : n_layers]) layer_bot(i)], "mm (바닥면)"));
echo(str("겹침 ", len(clashes), "개"));
for (c = clashes) echo(str("  겹침: ", c));
for (o = outside) echo(str("  층 밖: ", o));
for (t = too_tall) echo(str("  다음 층에 닿음: ", t));
