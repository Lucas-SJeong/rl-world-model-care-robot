// 15 Nucleo 받침 (PLA): 3층 뒤쪽에 Nucleo-F411RE(+ MPU-6050)를 놓는다.
// 보드 장착 구멍 위치를 쓰지 않는다 (01 오린 스페이서와 같은 방식): 네 모서리 기둥 위에 PCB를 얹고 모서리 턱으로 잡고,
// 벨크로 끈 하나가 보드 위를 좌우(y)로 가로질러 양쪽 끈 고리에 걸린다. 보드에는 아무것도 붙이지 않는다.
// - 기둥 높이 8: 아랫면 모포 헤더 핀이 바닥판에 닿지 않게 [가정]. IMU가 흔들리지 않게 끈은 단단히.
// - 앞뒤(x)는 빠듯하다 (뒤 판 끝 −2, 앞 05a 어깨 받침 +2): x 쪽 턱은 1.2mm로 얇게, 모서리에만.
// - 좌우 짧은 끝(y)은 턱을 모서리에만 두어 ST-LINK USB를 막지 않는다.
// - 판 고정: 바닥판 가로대에 x 12mm 긴 홈 4개, 판 아래에서 M3x16, 너트는 윗면 자리 (01과 같음).
// 좌표: 원점 = 3층 판 뒤 끝(몸체) · 로봇 가운데 · 3층 윗면, x 앞, y 왼쪽, z 위
include <../params.scad>
use <../lib/common.scad>

part = "print";      // "print" / "asm"
show_dummy = false;

c = fit_clear;
floor_t  = 3;
pin_clr  = 8;                       // PCB 아랫면 높이 (바닥판 윗면 위). 모포 핀 길이 [가정]
lip_up   = 4;                       // 턱이 PCB 아랫면 위로 올라오는 높이
lip_t    = 2.4;  lip_tx = 1.2;      // y 쪽 턱 / x 쪽(얇은) 턱 두께
post_l   = 10;                      // 모서리 기둥 길이 (y 방향, 모포 헤더 끝 바깥)
post_w   = 6;                       // 모서리 기둥 폭 (x 방향)
corner_l = 12;                      // 모서리 턱 x 길이 (y 끝)
bd_l = nucleo_size[0];  bd_w = nucleo_size[1];   // 보드 y 길이, x 폭
x_bd0 = 2;  x_bd1 = x_bd0 + bd_w;   // 보드 앞뒤 (조립의 xb + gap과 같음)
hy = bd_l / 2 + c;                  // 보드 끝 |y| + 여유
x_t0 = x_bd0 - c - lip_tx;  x_t1 = x_bd1 + c + lip_tx;   // 받침 앞뒤
ring = 6;                           // 바닥 테 폭
strap_w = 22;  strap_t = 3;  loop_m = 6;   // 끈 고리 (y 끝 바깥)
yo = hy + lip_t;                    // 턱 바깥 |y|
fy = 36;  fxs = [x_bd0 + 16, x_bd1 - 16];  fslot = waffle_pitch_x;   // 판 고정 긴 홈 [x 가운데들, |y|]

function nucleo_tray_box() = [[x_t0, -(yo + loop_m), 0], [x_t1 - x_t0, 2 * (yo + loop_m), floor_t + pin_clr + lip_up]];
function nucleo_z0() = floor_t;     // 보드 상자 아랫면 (핀 포함 높이 nucleo_size[2])

module nucleo_tray() {
    difference() {
        union() {
            // 바닥 테 + 고정 가로대 2개 (y ±fy)
            difference() {
                translate([x_t0, -yo, 0]) cube([x_t1 - x_t0, 2 * yo, floor_t]);
                translate([x_t0 + ring, -yo + ring, -1]) cube([x_t1 - x_t0 - 2 * ring, 2 * (yo - ring), floor_t + 2]);
            }
            for (s = [-1, 1]) translate([x_t0, s * fy - 6, 0]) cube([x_t1 - x_t0, 12, floor_t]);
            // 모서리 기둥 (PCB 받침) + 턱
            for (sx = [0, 1], sy = [-1, 1]) {
                xa = sx == 0 ? x_bd0 : x_bd1 - post_w;
                translate([xa, sy > 0 ? hy - c - post_l : -hy + c, 0]) cube([post_w, post_l, floor_t + pin_clr]);
                // y 끝 턱 (모서리 corner_l만)
                translate([sx == 0 ? x_t0 : x_t1 - corner_l, sy > 0 ? hy : -yo, 0]) cube([corner_l, lip_t, floor_t + pin_clr + lip_up]);
                // x 쪽 얇은 턱 (기둥 길이만)
                translate([sx == 0 ? x_t0 : x_bd1 + c, sy > 0 ? hy - post_l : -yo, 0]) cube([lip_tx, post_l + lip_t, floor_t + pin_clr + lip_up]);
            }
            // 끈 고리: y 끝 바깥 가운데, 다리 둘 + 윗판
            for (s = [-1, 1]) translate([(x_bd0 + x_bd1) / 2, s * (yo + loop_m / 2), 0]) difference() {
                translate([-(strap_w + 2 * wall) / 2, -loop_m / 2, 0]) cube([strap_w + 2 * wall, loop_m, floor_t + strap_t + 2]);
                translate([-strap_w / 2, -loop_m, floor_t]) cube([strap_w, 2 * loop_m, strap_t]);
            }
            // y 끝 테를 끈 고리까지 (고리 바닥)
            for (s = [-1, 1]) translate([(x_bd0 + x_bd1) / 2 - (strap_w + 2 * wall) / 2, s > 0 ? yo - 1 : -yo - loop_m, 0]) cube([strap_w + 2 * wall, loop_m + 1, floor_t]);
        }
        // 판 고정 M3 긴 홈 + 윗면 너트 자리
        for (x = fxs, s = [-1, 1]) translate([x, s * fy, 0]) {
            hull() for (dx = [-1, 1] * fslot / 2) translate([dx, 0, -1]) cylinder(d = m3_hole, h = floor_t + 2, $fn = 20);
            translate([0, 0, floor_t - m3_nut_h - 0.2]) hull() for (dx = [-1, 1] * fslot / 2) translate([dx, 0, 0]) cylinder(d = (m3_nut_af + c) / cos(30), h = 5, $fn = 6);
        }
    }
}

assert(floor_t - m3_nut_h - 0.2 >= 0.4, "15 너트 자리 아래가 너무 얇습니다");
assert(x_t0 >= 0.3 && x_t1 <= x_bd1 + 2 - 0.3, "15 받침이 판 뒤 끝이나 05a 어깨 받침에 닿습니다");
assert(fy + 6 < hy - post_l || fy - 6 > 0, "15 가로대가 모서리 기둥과 겹칩니다");

if (part == "print") nucleo_tray();
else {
    color("khaki") nucleo_tray();
    if (show_dummy) {
        color("white", 0.6) translate([x_bd0, -bd_l / 2, floor_t + pin_clr]) cube([bd_w, bd_l, 1.6]);
        color("lightsteelblue", 0.5) translate([0, -layer_w / 2, -layer_t]) cube([80, layer_w, layer_t]);
    }
}
echo(str("15 Nucleo 받침: ", x_t1 - x_t0, " x ", 2 * (yo + loop_m), " x ", floor_t + pin_clr + lip_up, "mm, 판 고정 M3x16 + 너트 4개 (x 12mm 긴 홈), 20mm 벨크로 끈 1개"));
