// 18 XVF3800 케이스 아랫판 (PLA) + 18b 스페이서 4개: 마이크를 4층에 바로 고정하고 스피커 선을 뺀다.
// 산 케이스(위·아래 두 쪽, 끼워 맞춤)에는 스피커 JST 선이 나갈 구멍이 없어서, 아랫판만 Seeed 공식 3D 파일로 다시 출력한다.
//   위 케이스(마이크 구멍, LED 링, 뮤트 버튼, USB-C·3.5mm 잭 창)는 산 것을 그대로 쓴다.
// 바꾼 점 (Seeed 아랫판 대비):
//   - 바닥에 스피커 JST 플러그가 지나가는 구멍 (JST 바로 아래). 플러그를 밖에서 넣어 보드에 꽂고 닫는다.
//   - 고무발 자리 대신 M3 고정 4곳: 바닥 x 긴 홈 + 안쪽 너트 칸. 4층 판 아래에서 M3x20, 판과 바닥 사이에 18b 스페이서.
//   - 바닥과 보드 아랫면 부품(가장 낮은 JST −6.7) 사이가 4.4mm라 너트(2.4)를 바닥 위에 그냥 둔다.
// 방향: USB-C·잭 창이 뒤(−x), 뮤트 버튼이 왼쪽(+y). JST 선은 바닥 구멍에서 스페이서 틈(6mm)으로 나와 옆으로.
// 이 파일은 cad/vendor/xvf3800_case_down.stl이 있어야 한다: python cad/tools/fetch_xvf_case.py (Seeed 파일은 저장소에 넣지 않음)
// 좌표 둘: STEP 좌표(x, y 위, z = 포트 쪽)로 고친 뒤, 조립은 "케이스 가운데 · 4층 윗면" 원점(x 앞, y 왼쪽, z 위)으로 옮긴다.
include <../params.scad>
use <../lib/common.scad>

part = "print";      // "print" = 아랫판 + 스페이서 4개, "asm" = 조립 자세 (위 케이스 포함)

c = fit_clear;
V = "../vendor/";
floor_y0 = -13.2;            // 아랫판 바깥 바닥 (STEP y). 그 아래 −14.6까지는 고무발
floor_t  = 2.0;              // 바닥 두께 [STEP 단면]
comp_y   = -6.74;            // 보드 아랫면 부품 가장 낮은 곳 (JST) [보드 STEP, 보드 윗면 y≈0]
jst_hole = [9, 9];           // PH 2핀 플러그(6 x 4.5)가 어느 방향이든 지나가게
// 고정 4곳 (조립 좌표 [x, y], 케이스 가운데 기준). y는 와플 격자 12의 배수, x는 긴 홈으로 격자 위상 흡수
mount_pts = [[30, 24], [30, -24], [-24, 24], [-24, -24]];
slot_l   = waffle_pitch_x;
boss_wall = 1.6;
nut_w    = (m3_nut_af + c) / cos(30);   // 너트 꼭짓점 지름
boss_h   = m3_nut_h + 0.8;  // 너트 칸 높이 (바닥 윗면 위)
sp_d     = 10;              // 18b 스페이서 지름

// 조립 좌표 [x, y] → STEP [x, z]: 포트(STEP +z)가 뒤(−x), STEP −x(뮤트)가 왼쪽(+y)
function to_step(p) = [-p[1], -p[0]];
module step_to_asm() { translate([0, 0, xvf_mount_h - floor_y0]) rotate([0, 0, -90]) rotate([90, 0, 0]) children(); }
module up_y() { rotate([-90, 0, 0]) children(); }   // 부품 z → STEP y

function mic_case_r() = xvf_case_d / 2;
function mic_case_z0() = xvf_mount_h;              // 케이스 바닥 (4층 윗면 위)
function mic_case_top() = xvf_mount_h + xvf_case_h;
function mic_jst_asm() = [-xvf_jst[1], -xvf_jst[0]];   // JST 구멍 (조립 좌표)
function mic_mount_pts() = mount_pts;

module case_down() {
    difference() {
        union() {
            // Seeed 아랫판 (고무발 빼고)
            intersection() {
                import(str(V, "xvf3800_case_down.stl"), convexity = 6);
                translate([-70, floor_y0, -70]) cube([140, 20, 140]);
            }
            // 너트 칸 벽 (바닥 윗면 위, x 긴 홈을 따라)
            for (p = mount_pts) let(q = to_step(p)) translate([q[0], floor_y0 + floor_t - 0.01, q[1]]) up_y()
                hull() for (d = [-1, 1] * slot_l / 2) translate([0, d, 0]) cylinder(d = nut_w + 2 * boss_wall, h = boss_h, $fn = 6);
        }
        for (p = mount_pts) let(q = to_step(p)) translate([q[0], floor_y0, q[1]]) up_y() {
            // M3 긴 홈 (조립 x = STEP −z = 부품 +y)
            hull() for (d = [-1, 1] * slot_l / 2) translate([0, d, -1]) cylinder(d = m3_hole, h = floor_t + 2, $fn = 20);
            // 너트 칸 (바닥 위)
            hull() for (d = [-1, 1] * slot_l / 2) translate([0, d, floor_t]) cylinder(d = nut_w, h = 10, $fn = 6);
        }
        // JST 플러그 구멍
        translate([xvf_jst[0], floor_y0 - 1, xvf_jst[1]]) up_y()
            linear_extrude(12) offset(r = 1.5) square(jst_hole - [3, 3], center = true);
    }
}

module case_up() { import(str(V, "xvf3800_case_up.stl"), convexity = 6); }

module mic_spacer() { difference() { cylinder(d = sp_d, h = xvf_mount_h, $fn = 32); translate([0, 0, -1]) cylinder(d = m3_hole, h = xvf_mount_h + 2, $fn = 20); } }

// 조립: 케이스 가운데 · 4층 윗면 원점
module mic_case_assembled(up = true) {
    color("khaki") step_to_asm() case_down();
    if (up) color("dimgray") step_to_asm() case_up();
    color("khaki") for (p = mount_pts) translate([p[0], p[1], 0]) mic_spacer();
}
// vendor 파일 없이 볼 때 (assembly 기본): 원통 + 스페이서
module mic_case_simple() {
    color("dimgray") translate([0, 0, xvf_mount_h]) cylinder(d = xvf_case_d, h = xvf_case_h, $fn = 90);
    color("khaki") for (p = mount_pts) translate([p[0], p[1], 0]) mic_spacer();
}

assert(floor_y0 + floor_t + boss_h < comp_y - 1, "18 너트 칸이 보드 아랫면 부품에 닿습니다");
assert(min([for (p = mount_pts) norm(p - mic_jst_asm())]) > sp_d / 2 + jst_hole[0] / 2 + 4, "18 스페이서가 JST 구멍에 너무 가깝습니다");
assert(max([for (p = mount_pts) norm(p) + slot_l / 2 + nut_w / 2 + boss_wall]) < xvf_case_d / 2 - 4, "18 고정 자리가 케이스 가장자리에 걸립니다");

if (part == "print") {
    // 아랫판: 바깥 바닥이 아래 (Seeed와 같은 방향)
    translate([0, 0, -floor_y0]) rotate([90, 0, 0]) case_down();
    for (i = [0 : 3]) translate([75, (i - 1.5) * 14, 0]) mic_spacer();
} else mic_case_assembled();

echo(str("18 XVF3800 케이스 아랫판: Ø", xvf_case_d, " (Seeed 아랫판 + JST 구멍 + M3 고정 4곳), 18b 스페이서 Ø", sp_d, " x ", xvf_mount_h, " 4개, M3x20 + 너트 4개 (4층 판 아래에서)"));
