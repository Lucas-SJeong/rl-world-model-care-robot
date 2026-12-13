// 05 어깨 (PLA): 05a 1축 서보 받침 L·R + 05b 2축 브래킷 L·R. R은 L의 거울상 (출력 때 거울로 뽑음)
// 어깨 1축(팔을 앞뒤로 흔듦, 축 y): 3층에 눕혀, 출력면이 바깥(+y)을 보게. 05a 받침이 앞쪽 절반을 양 볼로 잡는다.
// 어깨 2축(팔을 옆으로 벌림, 축 x): 판 귀 바깥에 세워, 출력면이 앞(+x). 05b가 1축 혼에 붙어 2축 서보 위쪽 절반을 잡는다.
// 팔(07)은 2축 서보의 출력 혼과 보조 혼에 U자로 붙어 아래로 매달린다 (07에서).
//
// 05a 조립: 책상에서 서보를 받침에 넣고 양 볼에서 동봉 M2x6 4개 → 받침을 3층 판에 M3x16 + 와셔 + 너트 2개 (안쪽 날개 긴 홈)
// 05b 조립: 브래킷 관을 1축 혼에 M3x6 4개 (안쪽 벽 구멍으로 드라이버) → 2축 서보를 아래에서 넣고 앞뒤 볼에서 M2x6 4개
//
// 05a 좌표: 1축 서보 몸체 가운데 = 원점, x 앞(서보 출력축은 뒤쪽 끝), y 바깥(출력면), z 위. 조립에서 (shoulder_x, sh_pitch_y, shoulder_z)
// 05b 좌표: 1축 출력축 = 원점(x, z), y는 로봇 기준 그대로 (바깥 +). 조립에서 (shoulder_ax, 0, shoulder_z)
include <../params.scad>
use <../lib/common.scad>
use <../lib/dummies.scad>

part = "print";      // "print" = 출력 배치 4개, "L" = 조립 위치의 L (05a + 05b)
show_dummy = false;

c       = fit_clear;
cheek_t = 3;         // 볼 두께. 서보 M2 = cheek_t + 3 → M2x6
wall_t  = 3;
top_t   = 3;
disc_t  = 4;         // 05b 혼 판 두께. 혼 나사 M3 = disc_t + 2 → M3x6
tube_r  = 13;        // 05b 관 바깥 반지름. 1축이 돌 때 이 원 안만 층 사이(y 판 귀 안쪽)를 지남
bore_r  = 10.5;      // 관 안 (혼 나사 머리 Ø5.5가 반지름 6.9에 있음 → 9.7)

// ---------- 05a 받침 ----------
a_in   = sts_t / 2 + c;               // 서보 면 |y| (받침 좌표)
a_x0   = 8;                           // 볼 뒤 끝. 커넥터(x +1.6)·혼(뒤 x -12.5, 칼라 r11)은 비움
a_x1   = sts_l / 2 + c + 3;           // 앞 벽 앞면
a_zb   = -sts_w / 2 - sh_base_t;      // 받침 바닥 = 3층 판 윗면
a_fl_y = -(sh_pitch_y - 1.5);         // 안쪽 날개 끝 (로봇 가운데에서 1.5mm)
a_slot_y = 1.5 + 2 + sh_slot_len / 2 - sh_pitch_y;   // 긴 홈 가운데 y
a_slot_x = [a_x0 + 3.5, a_x0 + 3.5 + waffle_pitch_x];

// 서보 몸체 좌표 → 받침 좌표: 서보 길이 x는 뒤(-x), 폭 y는 위(+z), 출력 z는 바깥(+y)
function a_pt(h) = [-h[0], 0, h[1]];

function shoulder_cradle_box() = [[-sts_l / 2, a_fl_y, a_zb], [a_x1 + sts_l / 2, a_in + cheek_t - a_fl_y, sts_w + sh_base_t]];

module td_along_y(d, t = 20) { rotate([90, 0, 0]) teardrop_hole(d, t); }   // 출력 위 = +z

module shoulder_cradle() {
    difference() {
        union() {
            // 바닥 (서보 전체 길이)
            translate([-sts_l / 2, -a_in - cheek_t, a_zb]) cube([a_x1 + sts_l / 2, 2 * (a_in + cheek_t), sh_base_t]);
            // 안쪽 날개
            translate([a_x0, a_fl_y, a_zb]) cube([a_x1 - a_x0, -a_fl_y - a_in, sh_base_t]);
            // 양 볼 (앞쪽 절반)
            for (s = [-1, 1]) translate([a_x0, s > 0 ? a_in : -a_in - cheek_t, a_zb]) cube([a_x1 - a_x0, cheek_t, sh_base_t + sts_w]);
            // 앞 벽 (낮게)
            translate([sts_l / 2 + c, -a_in - cheek_t, a_zb]) cube([3, 2 * (a_in + cheek_t), sh_base_t + sts_w / 2]);
        }
        // 볼 M2: 바깥 볼 = 서보 출력면 구멍, 안쪽 볼 = 아랫면 구멍 (뒤쪽 것만, 앞쪽 것은 혼·커넥터 근처)
        for (h = sts_case_holes_top) if (h[0] < -10) translate(a_pt(h) + [0, a_in + cheek_t / 2, 0]) td_along_y(sts_case_screw_hole, cheek_t + 2);
        for (h = sts_case_holes_bot) if (h[0] < -10) translate(a_pt(h) - [0, a_in + cheek_t / 2, 0]) td_along_y(sts_case_screw_hole, cheek_t + 2);
        // 판 고정 M3 긴 홈 (y 방향)
        for (x = a_slot_x) translate([x, a_slot_y, 0]) rotate([0, 0, 90]) slot(m3_hole, sh_slot_len);
    }
}

// ---------- 05b 2축 브래킷 ----------
b_yh  = sh_pitch_y + sts_horn_z1;            // 1축 혼 바깥면
b_yw  = sh_lift_y_in - c - wall_t;           // 안쪽 벽 안쪽 면
b_yc  = sh_lift_y_in + sts_w / 2;            // 2축 서보 가운데 y
b_yo  = sh_lift_y_in + sts_w + c;            // 바깥 끝
b_zc  = sh_lift_dz + sts_shaft_x;            // 2축 서보 가운데 z (출력축이 아래쪽 끝)
b_ztop = b_zc + sts_l / 2 + c;               // 서보 위 끝 + 여유 = 윗판 아랫면
b_xin = sts_t / 2 + c;                       // 볼 안쪽 면 |x|
b_zf0 = sh_lift_dz + sts_collar_d / 2 + 1.5; // 앞 볼 아래 끝: 출력 칼라 위
b_zb0 = b_zc - sts_conn_x + sts_conn_w / 2 + 1.5;   // 뒤 볼 아래 끝: 아랫면 커넥터 위
b_zw0 = -tube_r;                             // 안쪽 벽 아래 끝

// 서보 몸체 좌표 → 05b 좌표: 서보 길이 x는 아래(-z), 폭 y는 바깥(+y), 출력 z는 앞(+x)
function b_pt(h) = [0, b_yc + h[1], b_zc - h[0]];

function shoulder_lift_box() = [[-b_xin - cheek_t, b_yh, b_zw0], [2 * (b_xin + cheek_t), b_yo - b_yh, b_ztop + top_t - b_zw0]];
function shoulder_tube() = [tube_r, b_yh, b_yw + wall_t];   // 반지름, y 시작, y 끝
function shoulder_lift_axis() = [sh_lift_dz, b_yc];          // 2축 축 (z, y)

module td_along_x(d, t = 20) { rotate([0, 90, 0]) rotate([0, 0, 180]) teardrop_hole(d, t); }   // 출력 위 = -y

module shoulder_lift_bracket() {
    difference() {
        union() {
            // 1축 혼 판 + 관
            translate([0, b_yh, 0]) rotate([-90, 0, 0]) cylinder(r = tube_r, h = b_yw + wall_t - b_yh);
            // 안쪽 벽
            translate([-b_xin - cheek_t, b_yw, b_zw0]) cube([2 * (b_xin + cheek_t), wall_t, b_ztop + top_t - b_zw0]);
            // 앞 볼 (출력면), 뒤 볼 (아랫면)
            translate([b_xin, b_yw, b_zf0]) cube([cheek_t, b_yo - b_yw, b_ztop + top_t - b_zf0]);
            translate([-b_xin - cheek_t, b_yw, b_zb0]) cube([cheek_t, b_yo - b_yw, b_ztop + top_t - b_zb0]);
            // 윗판
            translate([-b_xin - cheek_t, b_yw, b_ztop]) cube([2 * (b_xin + cheek_t), b_yo - b_yw, top_t]);
        }
        // 관 안 + 안쪽 벽 드라이버 구멍
        translate([0, b_yh + disc_t, 0]) rotate([-90, 0, 0]) cylinder(r = bore_r, h = b_yw + wall_t - b_yh);
        // 1축 혼 M3 4개 + 가운데 나사 머리
        for (i = [-1, 1], j = [-1, 1]) translate([i * sts_horn_sq / 2, b_yh, j * sts_horn_sq / 2]) rotate([-90, 0, 0]) hole(sts_horn_screw_hole, 3 * disc_t);
        translate([0, b_yh, 0]) rotate([-90, 0, 0]) hole(sts_horn_center_d, 3 * disc_t);
        // 볼 M2: 앞 = 출력면 구멍, 뒤 = 아랫면 구멍 (위쪽 것만)
        for (h = sts_case_holes_top) if (h[0] < -10) translate(b_pt(h) + [b_xin + cheek_t / 2, 0, 0]) td_along_x(sts_case_screw_hole, cheek_t + 2);
        for (h = sts_case_holes_bot) if (h[0] < -10) translate(b_pt(h) - [b_xin + cheek_t / 2, 0, 0]) td_along_x(sts_case_screw_hole, cheek_t + 2);
    }
}

// ---------- 출력 배치 ----------
module shoulder_print() {
    // 05a: 바닥이 아래
    for (m = [0, 1]) translate([0, m * 90, -a_zb]) mirror([0, m, 0]) shoulder_cradle();
    // 05b: 바깥 끝(+y)이 아래 → 볼·관이 세로로 섬. 안쪽 벽·혼 판은 다리(bridge)
    for (m = [0, 1]) translate([90, m * 70, b_yo]) rotate([-90, 0, 0]) mirror([m, 0, 0]) shoulder_lift_bracket();
}

assert(b_yw > layer_out / 2, "05b 안쪽 벽이 판 귀 안쪽에 있습니다 (어깨가 돌 때 판에 닿음)");
assert(b_zf0 < b_pt(sts_case_holes_top[2])[2] - 2, "05b 앞 볼이 나사 구멍을 덮지 못합니다");
assert(a_slot_y + sh_slot_len / 2 + 3 < -a_in - cheek_t, "05a 날개 볼트 머리가 안쪽 볼에 닿습니다");

if (part == "print") shoulder_print();
else {
    translate([sts_shaft_x, sh_pitch_y, 0]) shoulder_cradle();   // 05a: 서보 가운데는 출력축보다 12.5 앞
    shoulder_lift_bracket();
}
if (show_dummy && part != "print") {
    translate([sts_shaft_x, sh_pitch_y, 0]) rotate([0, 0, 180]) rotate([90, 0, 0]) dummy_sts3215_full();
    translate([0, b_yc, b_zc]) rotate([0, 90, 0]) dummy_sts3215_full();
}
echo(str("05 어깨: 05a 받침 ", a_x1 + sts_l / 2, " x ", a_in + cheek_t - a_fl_y, "mm (M2x6 4개, M3x16+너트 2개) / 05b 브래킷 ",
         2 * (b_xin + cheek_t), " x ", b_yo - b_yh, " x ", b_ztop + top_t - b_zw0, "mm (M3x6 4개, M2x6 4개). 각 L·R"));
