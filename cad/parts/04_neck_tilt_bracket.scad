// 04 목 끄덕임 브래킷 (PLA)
// 목 좌우 서보의 출력 혼 위에 M3 나사 4개로 붙고, 끄덕임(tilt) 서보를 출력축이 옆(y)을 보게 눕혀 잡는다.
// 끄덕임 서보는 뒤쪽 양 옆 볼(cheek)에서 케이스 구멍 4개(양쪽 2개씩)에 동봉 M2 나사로 고정한다.
// 머리 프레임은 끄덕임 서보의 출력 혼과 보조 혼 양쪽에 붙는다 (머리 프레임 부품에서).
// 조립 순서: 이 브래킷을 좌우 서보 혼에 먼저 고정 → 끄덕임 서보를 올려 옆 나사 고정.
// 좌표: 좌우 서보 출력축 = 원점, 브래킷 바닥(혼 윗면) z=0, x 앞.
include <../params.scad>
use <../lib/common.scad>
use <../lib/dummies.scad>

show_dummy = false;

floor_t  = 5;      // 바닥 두께. 혼 나사 M3: 머리 자리 2mm 파고 아래 3mm + 혼 2mm 물림 → M3x5
cb_depth = 2;
cheek_t  = 3;      // 옆 볼 두께. 서보 고정 M2 길이 = cheek_t + 3 → M2x6
cheek_front = -11; // 옆 볼 앞 끝 (서보 몸체 좌표). 커넥터(x -1.6)와 혼 쪽은 비움
back_t   = 3;
tab_len  = 12;     // 뒤쪽 케이블 타이 날개

c   = fit_clear;
sx  = -sts_shaft_x;                 // 끄덕임 서보 몸체 가운데 x (출력축이 좌우 축 바로 위)
zc  = floor_t + sts_w / 2 + c;      // 끄덕임 서보 몸체 가운데 높이 = 끄덕임 축 높이
in_t = sts_t + 2 * c;               // 서보 두께 방향(y) 안쪽 폭
x_back = sx - sts_l / 2 - c;        // 서보 뒤 끝
x_front = sts_horn_sq / 2 + 5;      // 바닥 앞 끝 (혼 나사 자리까지)
top_z = floor_t + sts_w + 2 * c;
horn_screw_len = floor_t - cb_depth + 2;
case_screw_len = cheek_t + 3;

// 서보 몸체 좌표 (x, y) → 브래킷 좌표. 출력면(+z)은 -y 쪽, 아랫면은 +y 쪽
function face_pt(h, out) = [sx + h[0], out ? -in_t / 2 : in_t / 2, zc + h[1]];

// 조립 모델용 값
function neck_tilt_axis_z() = zc;
function neck_tilt_box() = [[x_back - back_t - tab_len, -in_t / 2 - cheek_t], [x_front - (x_back - back_t - tab_len), in_t + 2 * cheek_t, top_z]];

module neck_tilt_bracket() {
    difference() {
        union() {
            // 바닥
            translate([x_back - back_t, -in_t / 2 - cheek_t, 0]) cube([x_front - x_back + back_t, in_t + 2 * cheek_t, floor_t]);
            // 옆 볼 2개
            for (s = [-1, 1]) translate([x_back - back_t, s > 0 ? in_t / 2 : -in_t / 2 - cheek_t, 0])
                cube([sx + cheek_front - (x_back - back_t), cheek_t, top_z]);
            // 뒷벽
            translate([x_back - back_t, -in_t / 2 - cheek_t, 0]) cube([back_t, in_t + 2 * cheek_t, top_z]);
            // 케이블 타이 날개
            translate([x_back - back_t - tab_len, -in_t / 2 - cheek_t, 0]) cube([tab_len, in_t + 2 * cheek_t, 3]);
        }
        // 좌우 서보 혼 나사 4개 + 머리 자리 + 가운데 나사 머리 자리
        for (i = [-1, 1], j = [-1, 1]) translate([i * sts_horn_sq / 2, j * sts_horn_sq / 2, 0]) {
            hole(sts_horn_screw_hole);
            translate([0, 0, floor_t - cb_depth]) cylinder(d = m3_head_d + 0.4, h = 10);
        }
        hole(sts_horn_center_d);
        // 끄덕임 서보 고정 M2 (옆 볼, 가로 구멍 → 눈물방울)
        for (h = sts_case_holes_top) if (h[0] < cheek_front) translate(face_pt(h, true)) rotate([90, 0, 0]) teardrop_hole(sts_case_screw_hole, 20);
        for (h = sts_case_holes_bot) if (h[0] < cheek_front) translate(face_pt(h, false)) rotate([90, 0, 0]) teardrop_hole(sts_case_screw_hole, 20);
        // 케이블 타이 구멍
        for (s = [-1, 1]) translate([x_back - back_t - tab_len / 2, s * 9, 0]) cube([3, 5, 20], center = true);
    }
}

neck_tilt_bracket();
// 끄덕임 서보: 몸체 x → x, 몸체 y → z, 출력축(몸체 +z) → -y
if (show_dummy) translate([sx, 0, zc]) rotate([90, 0, 0]) dummy_sts3215_full();
echo(str("04 목 끄덕임 브래킷: 혼 고정 M3 x ", horn_screw_len, "mm 4개, 서보 고정 M2 x ", case_screw_len, "mm 4개. 끄덕임 축 높이 = 브래킷 바닥 + ", zc, "mm"));
