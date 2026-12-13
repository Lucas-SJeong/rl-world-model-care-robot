// 01 오린 스페이서 (PETG)
// 와플 플레이트 위에 놓고, 오린 개발 키트를 구멍 뚫기·접착 없이 모서리 턱으로 잡는다.
// 위에서 벨크로 끈 하나를 끈 구멍 두 개로 둘러 고정한다. 키트에는 아무것도 붙이지 않는다.
// 바닥은 와플 플레이트에 M3 볼트로 고정: 볼트는 플레이트 아래에서 올라오고, 너트는 바닥판 윗면 긴 홈 모양 자리에 묻힌다.
include <../params.scad>
use <../lib/common.scad>
use <../lib/dummies.scad>

show_dummy = false;  // true로 바꾸면 오린 더미를 함께 보여 준다 (출력 전 false)

floor_t   = 4;       // 바닥 두께 (너트 홈 2.6mm 뒤 1.4mm 남음)
lip_h     = 8;       // 모서리 턱 높이 (키트 바닥판만 잡는다)
lip_len   = 16;      // 모서리 턱 한쪽 길이. 가운데는 비워 포트를 막지 않는다
strap_w   = 22;      // 벨크로 끈 폭 (20mm 끈 기준)
strap_t   = 3;       // 끈 구멍 높이
margin    = 6;       // 키트 외곽에서 바닥판 끝까지 (끈 고리가 있는 긴 쪽 = 조립에서 좌우)
margin_w  = 3;       // 짧은 쪽(조립에서 앞뒤) 여유: 턱 벽 2.4 + 0.6. 2층 앞뒤 길이가 빠듯함

in_l  = orin_l + 2 * loose_clear;   // 키트가 들어갈 안쪽 크기
in_w  = orin_w + 2 * loose_clear;
out_l = in_l + 2 * margin;
out_w = in_w + 2 * margin_w;

// 와플 플레이트 고정: 키트 아래 4곳. 조립에서 스페이서 x(긴 쪽) = 로봇 y, 스페이서 y = 로봇 x.
// 로봇 y 격자는 위상을 앎 (가운데 큰 구멍 = y 0, 12의 배수) → 스페이서 x는 12의 배수에 둥근 구멍.
// 로봇 x 격자는 위상을 모름 → 스페이서 y 방향 12mm 긴 홈 (어디에 놓여도 격자 구멍 하나에 걸림).
// 볼트는 판 아래에서 올라오고, 너트는 바닥판 윗면의 긴 홈 모양 자리에 들어가 돌지 않는다 (와셔 없이).
nut_keep = lip_len / 2 + 4;
fx = floor((in_l / 2 - nut_keep) / waffle_pitch_x) * waffle_pitch_x;
fy = 24;                                // 긴 홈 가운데 |y|
fslot = waffle_pitch_x;                 // 긴 홈 길이
fasteners = [[fx, fy], [-fx, fy], [fx, -fy], [-fx, -fy]];
function orin_spacer_size() = [out_l, out_w, floor_t];   // 조립용 (스페이서 좌표)

module corner_lip() {
    // 안쪽 모서리가 원점, 바깥으로 L자
    translate([-wall, -wall, 0]) cube([lip_len + wall, wall, lip_h]);
    translate([-wall, -wall, 0]) cube([wall, lip_len + wall, lip_h]);
}

module orin_spacer() {
    difference() {
        union() {
            rounded_box([out_l, out_w, floor_t], r = 4);
            // 모서리 턱 4개
            for (sx = [-1, 1], sy = [-1, 1])
                translate([sx * in_l / 2, sy * in_w / 2, floor_t])
                    mirror([sx > 0 ? 1 : 0, 0, 0]) mirror([0, sy > 0 ? 1 : 0, 0]) corner_lip();
            // 끈 고리: 좌우 가운데에 다리 두 개 + 윗판
            for (sx = [-1, 1])
                translate([sx * (in_l / 2 + margin / 2), 0, floor_t])
                    difference() {
                        translate([-margin / 2, -(strap_w + 2 * wall) / 2, 0])
                            cube([margin, strap_w + 2 * wall, strap_t + 2]);
                        translate([-margin, -strap_w / 2, 0]) cube([2 * margin, strap_w, strap_t]);
                    }
        }
        // 와플 플레이트 볼트 구멍 + 윗면 너트 홈
        for (p = fasteners) translate([p[0], p[1], 0]) rotate([0, 0, 90]) {
            slot(m3_hole, fslot);
            translate([0, 0, floor_t - m3_nut_h - 0.2]) linear_extrude(10)
                hull() for (s = [-1, 1]) translate([s * fslot / 2, 0]) circle(d = (m3_nut_af + fit_clear) / cos(30), $fn = 6);
        }
        // 통풍·무게 줄이기 창 (키트 아래 가운데)
        for (i = [-1 : 1])  // 너트 자리와 겹치지 않게 가운데 3줄만
            translate([i * 14, 0, 0]) hull() {
                translate([0, -in_w / 2 + 18, 0]) hole(8);
                translate([0,  in_w / 2 - 18, 0]) hole(8);
            }
    }
}

assert(fy + fslot / 2 + m3_nut_af < in_w / 2, "01 긴 홈이 키트 밖으로 나갑니다");
assert(margin_w >= wall + 0.5, "01 짧은 쪽 여유가 턱 벽보다 작습니다");

orin_spacer();
echo(str("01 오린 스페이서: ", out_l, " x ", out_w, "mm, 판 고정 M3x16 + 너트 4개 (y 방향 12mm 긴 홈)"));
if (show_dummy) translate([0, 0, floor_t]) dummy_orin();
