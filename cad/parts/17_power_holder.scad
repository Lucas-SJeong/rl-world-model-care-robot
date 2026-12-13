// 17 전원 분기 홀더 (PLA): 1층 앞 끝, LB-012 앞에 C 계통 WAGO 221-413 2개(+, −)와 인라인 퓨즈 홀더를 둔다.
// 자리: LB-012 앞면에서 판 앞 끝까지 약 16mm. WAGO(18.8 x 8.4 x 18.6)를 옆으로 눕혀 세운다:
//   두께 8.4가 앞뒤(x), 레버 면이 앞(+x, 앞 커버 쪽으로 열림), 전선 입구가 바깥 좌우(±y, 왼쪽 +, 오른쪽 −).
// 퓨즈 홀더(미니 블레이드 인라인, 16AWG)는 WAGO 위에 좌우로 눕혀 뒷벽 위 끈 구멍 2개로 케이블 타이.
// 판 고정: 앞 날개를 1층 앞 끝 판 귀(|y| 12, 10b 받침이 쓰지 않는 귀) 윗면에 얹고 M3x16 + 너트 2개 (귀 기존 구멍, 판 아래에서 볼트).
// 스위치는 11 몸통 시트 뒤쪽 구멍에 단다 (여기 없음). 배선 순서: 배터리 → 퓨즈 → 스위치 → WAGO.
// 좌표: 원점 = 1층 앞 끝(판 몸체) · 로봇 가운데 · 1층 윗면, x 앞, y 왼쪽, z 위
include <../params.scad>
use <../lib/common.scad>

part = "print";      // "print" / "asm"
show_dummy = false;

c = fit_clear;
wago = [18.8, 8.4, 18.6];    // WAGO 221-413 [폭(입구 줄), 높이(레버 면까지), 길이(입구 방향)] [데이터시트]
fuse = [40, 15, 12];         // 인라인 퓨즈 홀더 몸체 [길이, 폭, 높이] [가정]
floor_t = 2;  wall_t = 1.6;  fl_t = 4;
x0 = -16;                    // 뒷벽 뒷면 (LB-012 앞면 −18 + 2)
xw0 = x0 + wall_t;  xw1 = xw0 + wago[1] + 2 * c;   // WAGO 칸 앞뒤
L = wago[2] + c;             // 칸 y 길이
side_t = 1.2;                // 바깥 옆벽 (전선 창이 뚫림)
yh = 0.8 + L + side_t;       // 칸 바깥 |y| (가운데 벽 1.6)
zw1 = floor_t + wago[0] + c; // WAGO 윗면
wall_h = zw1 + fuse[2];      // 뒷벽 높이 (퓨즈 홀더 위 끝까지)
fl_x1 = plate_tab_out - 0.5; // 날개 앞 끝
fl_y = max(plate_tab_ys[0] + 5, 0);
lip = 1.2;                   // 앞 모서리 턱 (WAGO가 앞으로 빠지지 않게, 레버는 가리지 않음)

function power_holder_box() = [[x0, -yh, 0], [xw1 + lip - x0, 2 * yh, wall_h]];
function wago_box() = [[xw0 + c, -0.8 - L + c, floor_t], [wago[1], 2 * L - 2 * c + 1.6, wago[0]]];
function fuse_box() = [[xw0, -fuse[0] / 2, zw1], [fuse[1], fuse[0], fuse[2]]];
function power_flange_box() = [[xw1, -fl_y, 0], [fl_x1 - xw1, 2 * fl_y, fl_t]];

module power_holder() {
    difference() {
        union() {
            // 바닥 + 뒷벽 + 가운데 벽
            translate([x0, -yh, 0]) cube([xw1 + lip - x0, 2 * yh, floor_t]);
            for (s = [-1, 1]) translate([x0, s > 0 ? yh - side_t : -yh, 0]) cube([xw1 - x0, side_t, zw1]);
            translate([x0, -yh, 0]) cube([wall_t, 2 * yh, wall_h]);
            translate([x0, -0.8, 0]) cube([xw1 - x0, 1.6, zw1]);
            // 앞 모서리 턱: 칸 바깥 끝 두 곳 + 가운데
            for (y = [-yh, yh - 2]) translate([xw1, y, 0]) cube([lip, 2, zw1 * 0.6]);
            // 앞 날개 (판 귀 윗면까지)
            translate([xw1 - 0.01, -fl_y, 0]) cube([fl_x1 - xw1, 2 * fl_y, fl_t]);
        }
        // WAGO 칸 (위에서 넣음)
        for (s = [-1, 1]) translate([xw0, s > 0 ? 0.8 : -0.8 - L, floor_t]) cube([wago[1] + 2 * c, L, wago[0] + 10]);
        // 바깥 옆벽 전선 창 (입구 줄 앞에서 보이게, 앞뒤 1.2 테두리만 남김)
        for (s = [-1, 1]) translate([xw0 + 1.2, s > 0 ? yh - side_t - 1 : -yh - 1, floor_t + 1]) cube([wago[1] + 2 * c - 2.4, side_t + 2, wago[0] + 10]);
        // 날개 M3: 판 귀 구멍 (x 긴 홈, 위치 [가정]) + 윗면 너트 자리
        for (s = [-1, 1]) translate([plate_tab_hole_x, s * plate_tab_ys[0], 0]) {
            slot(m3_hole, 2);
            translate([0, 0, fl_t - m3_nut_h - 0.2]) hull() for (dx = [-1, 1]) translate([dx, 0, 0]) cylinder(d = (m3_nut_af + c) / cos(30), h = 5, $fn = 6);
        }
        // 퓨즈 홀더 케이블 타이 구멍 (뒷벽 위, x 관통)
        for (s = [-1, 1]) translate([x0 - 1, s * 12 - 2.5, zw1 + fuse[2] / 2 - 1.5]) cube([wall_t + 2, 5, 3]);
    }
}

assert(x0 >= -18 + 1.5, "17 뒷벽이 LB-012에 닿습니다");
assert(wall_h < layer_gaps[1] - 1, "17 퓨즈 홀더가 2층 판에 닿습니다");
assert(fl_y + 1 < max(plate_tab_ys) - 5, "17 날개가 10b 받침 판 귀까지 갑니다");
assert(xw1 + lip < -1.5 || yh < 19, "17 칸이 10b 받침에 닿습니다");

if (part == "print") power_holder();   // 바닥이 아래
else {
    color("khaki") power_holder();
    if (show_dummy) {
        color("orange", 0.7) translate(wago_box()[0]) cube(wago_box()[1]);
        color("red", 0.6) translate(fuse_box()[0]) cube(fuse_box()[1]);
        color("lightsteelblue", 0.5) translate([-40, -layer_w / 2, -layer_t]) cube([40, layer_w, layer_t]);
        for (y = plate_tab_ys, s = [-1, 1]) color("lightsteelblue", 0.5) translate([0, s * y - 3, -layer_t]) cube([plate_tab_out, 6, layer_t]);
    }
}
echo(str("17 전원 분기 홀더: ", fl_x1 - x0, " x ", 2 * yh, " x ", wall_h, "mm, WAGO 221-413 2개 + 퓨즈 홀더, 판 귀에 M3x16 + 너트 2개, 케이블 타이 1개"));
