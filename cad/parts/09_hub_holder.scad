// 09 USB 허브 거치대 (PLA)
// 허브(Waveshare USB3.2-Gen1-HUB-4U)는 층 위에 자리가 없어 1층 뒤 끝 바깥에 세워 단다.
// (12/07) 판매처 개요 치수로 다시 설계: 몸체 72.2 x 44.8 x 27.6, 양 끝 귀(전체 86, 두께 2.1, 붙이는 면과 같은 평면)에 긴 홈 2개씩.
//   포트는 두 긴 변에 있다 (한쪽 = DC 잭·업스트림 USB·7~36V 나사 단자·PWR LED, 반대쪽 = USB1~4).
//   그래서 긴 변을 위아래로 두면 아래 포트가 와플 파이 윗판(35mm 밑)에 막힌다 → 허브를 세로로 세워(길이 = z) 포트가 좌우(±y)로 나가게.
//   다운스트림 USB1~4는 왼쪽(+y), 업스트림·전원은 오른쪽(−y) [정함, 반대로 달아도 됨].
// 허브 고정: 붙이는 면을 판 뒷면에 대고, 귀 긴 홈 4곳에 M3x10 (머리는 귀 쪽), 너트는 판 앞면 기둥의 너트 칸.
//   위 기둥은 2층 판 귀(윗면 +44) 바로 위, 아래 기둥은 1층 판 아래. 귀 홈이 y로 10mm 길어 위치 오차를 받는다.
// 판 고정: 위쪽 날개를 1층 뒤 끝 판 귀(|y| 12, 24) 윗면에 얹고 M3x16 + 와셔 + 너트 4개 (귀 기존 구멍, 판에는 구멍 안 뚫음).
// 좌표: 원점 = 1층 판 뒤 끝(몸체) · 1층 윗면 · 가운데, x 앞(로봇 안쪽), y 왼쪽, z 위
include <../params.scad>
use <../lib/common.scad>

part = "print";      // "print" = 출력 배치, "asm" = 조립 자세
show_dummy = false;

c = fit_clear;
hub_l = hub_size[0];  hub_w = hub_size[1];  hub_d = hub_size[2];
ear_l = hub_ear[0];   ear_t = hub_ear[1];
plate_t  = 3;        // 세운 판 두께
flange_t = 4;        // 날개 두께. 볼트 = 날개 4 + 판 귀 9 + 와셔·너트 → M3x16
boss_d   = 9;  boss_l = 4;   // 너트 기둥 (판 앞면 → 앞으로). 볼트 = 귀 2.1 + 판 3 + 기둥 4 → M3x10
gus_ys = [0, 18];  gus_h = 10;   // 날개 보강 |y| (볼트 머리 12·24 사이)

x_p1 = -(plate_tab_out + 0.5);    // 판 앞면: 판 귀 끝보다 0.5 뒤
x_p0 = x_p1 - plate_t;
x_h1 = x_p0 - c;                  // 허브 붙이는 면
x_h0 = x_h1 - hub_d;              // 허브 뒷면
l2_tab_top = layer_gaps[1] + layer_t;                // 2층 판(귀) 윗면 (1층 윗면 기준)
z_us = l2_tab_top + boss_d / 2 + 0.8;                // 위 귀 홈 가운데: 위 기둥이 2층 판 귀 위로
z_h1 = z_us + hub_slot[1];                           // 허브 위 끝 (귀 끝)
z_h0 = z_h1 - ear_l;                                 // 허브 아래 끝
z_ls = z_h0 + hub_slot[1];                           // 아래 귀 홈 가운데
hole_y = hub_slot[2] / 2;
z_bot = z_h0 - 2;  z_top = z_h1 + 2;                 // 판 위아래 끝
pw   = hub_w / 2 + 2;             // 판 |y|
fl_y = max(plate_tab_ys) + 6;     // 날개 |y|
fl_x1 = -0.5;                     // 날개 앞 끝 (판 몸체 끝 앞으로 나가지 않음)
win = [[z_ls + boss_d / 2 + 3, -3], [flange_t + gus_h + 2, z_us - boss_d / 2 - 3]];   // 무게 줄이기 창 z 범위
win_y = pw - 5;

// 조립 모델용
function hub_holder_box() = [[x_p0, -fl_y, z_bot], [max(fl_x1, x_p1 + boss_l) - x_p0, 2 * fl_y, z_top - z_bot]];
function hub_box() = [[x_h0, -hub_w / 2, z_h0], [hub_d, hub_w, ear_l]];   // 귀 포함 길이

module hub_holder() {
    difference() {
        union() {
            // 세운 판
            translate([x_p0, -pw, z_bot]) cube([plate_t, 2 * pw, z_top - z_bot]);
            // 날개 (판 귀 윗면)
            translate([x_p0, -fl_y, 0]) cube([fl_x1 - x_p0, 2 * fl_y, flange_t]);
            // 날개 보강 (판 앞면 → 날개 위)
            for (y = gus_ys, s = [-1, 1]) if (y > 0 || s > 0)
                translate([0, s * y + 1.5, 0]) rotate([90, 0, 0]) linear_extrude(3)
                    polygon([[x_p1 - 0.01, flange_t], [fl_x1 - 1, flange_t], [x_p1 - 0.01, flange_t + gus_h]]);
            // 너트 기둥 4개 (판 앞면)
            for (z = [z_ls, z_us], s = [-1, 1]) translate([x_p1 - 0.01, s * hole_y, z]) rotate([0, 90, 0]) cylinder(d = boss_d, h = boss_l + 0.01, $fn = 32);
        }
        // 날개 M3 (판 귀 구멍, x 방향 긴 홈: 구멍 위치 [가정])
        for (y = plate_tab_ys, s = [-1, 1]) translate([-plate_tab_hole_x, s * y, flange_t / 2]) hull() for (dx = [-1, 1]) translate([dx, 0, 0]) teardrop_hole(m3_hole, flange_t + 2);
        // 허브 귀 M3 (x 관통) + 너트 칸 (기둥 앞면에서). 출력 때 가로 → 눈물방울 지붕이 위(−y)
        for (z = [z_ls, z_us], s = [-1, 1]) translate([0, s * hole_y, z]) {
            translate([(x_p0 + x_p1 + boss_l) / 2, 0, 0]) rotate([0, 90, 0]) mirror([0, 1, 0]) teardrop_hole(m3_hole, plate_t + boss_l + 2);
            translate([x_p1 + boss_l - m3_nut_h - 0.4, 0, 0]) rotate([0, 90, 0]) rotate([0, 0, 90]) cylinder(d = (m3_nut_af + c) / cos(30), h = 5, $fn = 6);
        }
        // 무게 줄이기 창 2개 (허브 몸체 뒤)
        for (zr = win) translate([x_p0 - 1, -win_y, zr[0]]) cube([plate_t + 2, 2 * win_y, zr[1] - zr[0]]);
    }
}

module hub_holder_print() {
    // 옆으로 눕혀 출력: -y 끝면이 바닥. 판·날개·기둥이 모두 세로로 섬
    translate([0, 0, fl_y]) rotate([-90, 0, 0]) hub_holder();
}

assert(x_p1 < -plate_tab_out, "09 판이 판 귀에 닿습니다");
assert(z_us - boss_d / 2 > l2_tab_top + 0.5, "09 위 너트 기둥이 2층 판 귀에 닿습니다");
assert(z_ls + boss_d / 2 < -layer_t - 1, "09 아래 너트 기둥이 1층 판에 닿습니다");
assert(z_h0 > -(layer_gaps[0] + layer_t) + 15, "09 허브가 와플 파이 윗판에 너무 가깝습니다");
for (zr = win) assert(zr[1] - zr[0] > 8, "09 무게 줄이기 창이 너무 작습니다");

if (part == "print") hub_holder_print();
else hub_holder();
if (show_dummy && part != "print") {
    color("silver", 0.6) translate([x_h0, -hub_w / 2, z_h0 + (ear_l - hub_l) / 2]) cube([hub_d, hub_w, hub_l]);
    color("silver", 0.6) for (z = [z_h0, z_h1 - (ear_l - hub_l) / 2]) translate([x_h1 - ear_t, -hub_w / 2, z]) cube([ear_t, hub_w, (ear_l - hub_l) / 2]);
    color("lightsteelblue", 0.6) translate([0, -layer_out / 2, -layer_t]) cube([30, layer_out, layer_t]);
    color("lightsteelblue", 0.6) translate([0, -layer_out / 2, layer_gaps[1]]) cube([30, layer_out, layer_t]);
}
echo(str("09 USB 허브 거치대: ", max(fl_x1, x_p1 + boss_l) - x_p0, " x ", 2 * fl_y, " x ", z_top - z_bot, "mm, 판 귀에 M3x16 + 와셔 + 너트 4개, 허브 귀에 M3x10 + 너트 4개. 허브 아래 끝 1층 윗면 ", z_h0, "mm"));
