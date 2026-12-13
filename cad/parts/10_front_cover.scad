// 10 앞면 커버 (PLA) + 10b 고정 받침 4개 ("print" 배치에 함께, 한 판에 출력)
// 몸통 앞면 하나만 출력 (옆·뒤·머리 뒤는 포맥스/PP 시트). 앞으로 나온 스피커(층 앞 끝 + 28)까지 덮는 얕은 상자 모양.
// 안쪽 면에 동박 테이프를 붙여 MPR121 터치 전극으로 쓴다 (PLA 2.4mm 너머로 감지). 전극 자리는 스피커 그릴 위아래의 평평한 면.
// 떼어 낼 수 있게: 판에는 10b 받침 4개를 고정해 두고, 커버는 앞에서 M3x10 4개로 받침에 조인다.
//   10b 아래 2개: 1층 앞 끝 판 귀(|y| 24) 윗면. 위 2개: 4층 앞 끝 판 귀 아랫면 (같은 부품을 뒤집어 씀)
//   판 귀 기존 구멍에 M3x20 + 너트. 판에는 구멍을 뚫지 않는다.
// 아래 끝은 라이다(윗면 141) 위, 위 끝은 4층 윗면. 옆은 몸통 폭 ±70 (팔은 |y| 77 바깥).
// 좌표: x = 층 앞 끝(판 몸체)에서 앞으로, y 왼쪽, z = 로봇 높이 그대로 (base_link)
include <../params.scad>
use <../lib/common.scad>
use <08_mic_speaker.scad>

part = "print";      // "print" = 커버 출력 배치, "anchor" = 10b 받침 출력 배치 4개, "asm" = 조립 자세
show_dummy = false;

c = fit_clear;
function l_bot(i) = i == 1 ? tb_top_z + layer_gaps[0] : l_bot(i - 1) + layer_t + layer_gaps[i - 1];
function l_top(i) = l_bot(i) + layer_t;

cov_t   = 2.4;                            // 판 두께 (0.4 노즐 6줄). 동박 터치가 이 두께 너머로 감지됨
cov_hw  = 70;                             // 폭 반
x_ci    = spk_front_from_edge() + 0.5;    // 앞판 안쪽 면: 스피커 앞면 + 0.5
x_co    = x_ci + cov_t;
x_rb    = 0;                              // 옆판 뒤 끝 = 층 앞 끝 (앞 서포트 |y| 64 + 3.5를 비킴)
z_bot   = l_bot(1) - 2;                   // 아랫면 (라이다 윗면 141 위)
z_top   = l_top(4);
ch      = 8;                              // 앞 모서리 45° 모따기 (앞판을 바닥에 두고 출력)
top_x0  = plate_tab_out + 1.5;            // 윗판은 여기부터 앞으로 (4층 판 귀 위 볼트 머리를 비킴)
spk_z   = l_top(2) + spk_cz_above_l2();   // 스피커 가운데 높이
grille_r = 20;  grille_d = 3;  grille_p = 5;

// 10b 받침
a_tab_y = max(plate_tab_ys);              // 쓰는 판 귀 |y|
a_scr_dy = 7;                             // 커버 나사는 판 귀 볼트보다 바깥으로 7 (두 너트 자리 사이 1mm)
a_x0 = -1.5;  a_x1 = plate_tab_out + 1;   // 받침 앞뒤 (앞면 = 판 귀 끝 + 1, 뒤는 1층 퓨즈함을 비킴)
a_y0 = a_tab_y - 5;  a_y1 = a_tab_y + a_scr_dy + 5;
a_h  = 12;
scr_y  = a_tab_y + a_scr_dy;              // 커버 나사 |y|
scr_zs = [l_top(1) + a_h / 2, l_bot(4) - a_h / 2];   // 커버 나사 높이 (아래, 위)
boss_r = 4.5;  boss_floor = 3;

// 조립 모델용 상자 (평평한 판만 근사): [최소 모서리, 크기, 무게 비율]
function cover_boxes() = [
    [[x_ci, -cov_hw, z_bot], [cov_t, 2 * cov_hw, z_top - z_bot], 0.55],                         // 앞판
    [[x_rb, cov_hw - cov_t, z_bot], [x_ci - x_rb, cov_t, z_top - z_bot], 0.15],                // 옆 L
    [[x_rb, -cov_hw, z_bot], [x_ci - x_rb, cov_t, z_top - z_bot], 0.15],                       // 옆 R
    [[x_rb, -cov_hw, z_bot], [x_ci - x_rb, 2 * cov_hw, cov_t], 0.07],                          // 아랫판
    [[top_x0, -cov_hw, z_top - cov_t], [x_ci - top_x0, 2 * cov_hw, cov_t], 0.08]];             // 윗판
function cover_anchor_boxes() = [for (z = [l_top(1), l_bot(4) - a_h], s = [-1, 1])
    [[a_x0, s > 0 ? a_y0 : -a_y1, z], [a_x1 - a_x0, a_y1 - a_y0, a_h]]];
function cover_boss_boxes() = [for (z = scr_zs, s = [-1, 1]) [[a_x1 + 0.3, s * scr_y - boss_r, z - boss_r], [x_ci - a_x1 - 0.3, 2 * boss_r, 2 * boss_r]]];
function cover_front_x() = x_co;
function cover_top() = [top_x0, x_co, z_top, cov_hw];   // 윗판 [x0, x1, 윗면 z, |y|] (끄덕임 검사용)

module chamfer_box(x0, x1, hw, z0, z1, k) {
    hull() {
        translate([x0, -hw, z0]) cube([x1 - k - x0, 2 * hw, z1 - z0]);
        translate([x0, -(hw - k), z0 + k]) cube([x1 - x0, 2 * (hw - k), z1 - z0 - 2 * k]);
    }
}

module front_cover() {
    k_in = ch - cov_t * (sqrt(2) - 1);
    difference() {
        union() {
            difference() {
                chamfer_box(x_rb, x_co, cov_hw, z_bot, z_top, ch);
                chamfer_box(x_rb - 1, x_ci, cov_hw - cov_t, z_bot + cov_t, z_top - cov_t, k_in);
                // 윗판은 top_x0부터 (뒤쪽은 열림)
                translate([x_rb - 1, -(cov_hw - cov_t), z_top - cov_t - 1]) cube([top_x0 + 1 - x_rb, 2 * (cov_hw - cov_t), cov_t + 2]);
            }
            // 나사 기둥 4개 (앞판 → 10b 받침 앞면 + 0.3)
            for (z = scr_zs, s = [-1, 1]) translate([a_x1 + 0.3, s * scr_y, z]) rotate([0, 90, 0]) cylinder(r = boss_r, h = x_ci - a_x1 - 0.3 + 0.5);
        }
        // 나사 구멍 + 앞에서 들어가는 머리 구멍 (기둥 바닥 boss_floor만 남김)
        for (z = scr_zs, s = [-1, 1]) translate([0, s * scr_y, z]) rotate([0, 90, 0]) {
            translate([0, 0, a_x1 - 1]) cylinder(d = m3_hole, h = 10);
            translate([0, 0, a_x1 + 0.3 + boss_floor]) cylinder(d = m3_head_d + 0.5, h = 50);
        }
        // 스피커 그릴 (육각 배열 구멍)
        for (i = [-6 : 6], j = [-6 : 6]) let(p = [i * grille_p + (j % 2) * grille_p / 2, j * grille_p * sqrt(3) / 2])
            if (norm(p) <= grille_r) translate([x_ci - 1, p[0], spk_z + p[1]]) rotate([0, 90, 0]) cylinder(d = grille_d, h = cov_t + 2, $fn = 16);
    }
}

// 10b 받침 하나 (L 아래 자세: 1층 판 귀 윗면에 얹힘, z 0 = 판 귀 윗면). R은 거울, 위쪽은 이것을 x축으로 180° 돌린 것
module cover_anchor() {
    difference() {
        translate([a_x0, a_y0, 0]) cube([a_x1 - a_x0, a_y1 - a_y0, a_h]);
        // 판 귀 볼트 (세로, x 긴 홈) + 윗면 너트 자리
        translate([plate_tab_hole_x, a_tab_y, 0]) {
            slot(m3_hole, 2);
            translate([0, 0, a_h - m3_nut_h - 0.2]) hull() for (dx = [-1, 1]) translate([dx, 0, 0]) cylinder(d = (m3_nut_af + c) / cos(30), h = 10, $fn = 6);
        }
        // 커버 나사 (가로, x) + 위에서 넣는 너트 홈
        translate([0, scr_y, a_h / 2]) {
            rotate([0, 90, 0]) rotate([0, 0, 90]) teardrop_hole(m3_hole, 30);
            translate([0, -(m3_nut_af + c) / 2, -(m3_nut_af + c) / 2]) cube([m3_nut_h + c, m3_nut_af + c, a_h]);
        }
    }
}

module cover_anchors_assembled() {
    for (s = [-1, 1]) mirror([0, s > 0 ? 0 : 1, 0]) {
        translate([0, 0, l_top(1)]) cover_anchor();
        translate([0, 0, l_bot(4)]) mirror([0, 0, 1]) cover_anchor();
    }
}

assert(x_ci > spk_front_from_edge(), "10 커버가 스피커 앞면에 닿습니다");
assert(a_y0 > a_tab_y - 6 && scr_y - (m3_nut_af + c) / 2 > a_tab_y + (m3_nut_af + c) / 2 + 0.8, "10b 너트 홈이 판 귀 볼트에 닿습니다");
assert(z_bot > tb_lidar_top + 3, "10 커버가 라이다 높이까지 내려옵니다");

module anchors_print() { for (i = [0 : 3]) translate([0, (i - 1.5) * 26, 0]) mirror([0, i % 2, 0]) translate([0, -a_y0 - (a_y1 - a_y0) / 2, 0]) cover_anchor(); }
if (part == "print") {
    translate([0, 0, x_co]) rotate([0, 90, 0]) translate([0, 0, -(z_bot + z_top) / 2]) front_cover();   // 앞면이 바닥
    translate([(z_top - z_bot) / 2 + 6, 0, 0]) anchors_print();   // 10b 4개를 옆에 (A1 mini 180mm 판 안)
}
else if (part == "anchor") anchors_print();
else { front_cover(); color("khaki") cover_anchors_assembled(); }
if (show_dummy && part == "asm") color("black", 0.6)
    translate([spk_front_from_edge() - speaker_size[2], -speaker_size[0] / 2, spk_z - speaker_size[1] / 2]) cube([speaker_size[2], speaker_size[0], speaker_size[1]]);
echo(str("10 앞면 커버: ", 2 * cov_hw, " x ", z_top - z_bot, " x ", x_co - x_rb, "mm (앞면 바닥 출력), 커버 나사 M3x10 4개 / 10b 받침 4개 (L 2, R 2): 판 귀에 M3x20 + 너트"));
