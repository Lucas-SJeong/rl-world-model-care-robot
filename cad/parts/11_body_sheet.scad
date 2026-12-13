// 11 몸통 시트 (옆·뒤) + 11b 시트 클립 8개 (PLA)
// 옆·뒤는 PP 시트 한 장을 U자로 접어 두른다 (뒤 모서리 2곳 굽힘). 앞은 10 앞면 커버.
// 시트 앞 끝은 커버 옆판 바깥에 겹친다 (커버는 앞으로 빼면 빠짐). 위아래는 커버와 같은 높이.
// 시트는 11b 클립에 M3x10 + 너트로 조인다. 클립은 층 서포트에 끼운다 (앞: 1→2·2→3층 틈, 뒤: 1→2·3→4층 틈). 판·서포트에는 아무것도 하지 않는다.
// 옆면에는 어깨가 앞뒤로 돌 때 05b가 지나는 자리를 위가 열린 U자 홈으로 뚫는다. 2층 오린 옆에는 통풍 홈, 뒤에는 전원 스위치 구멍.
//
// part: "clip" = 11b 클립 출력 배치 8개, "sheet" = 시트 전개도 (2D, DXF로 내보냄), "asm" = 조립 자세 (3D)
// 좌표: 로봇 좌표 그대로 (base_link). 전개도: u = 왼쪽 앞 끝에서 시트를 따라 잰 길이, v = 높이 z
include <../params.scad>
use <../lib/common.scad>
use <05_shoulder.scad>
use <10_front_cover.scad>

part = "clip";
c = fit_clear;
function l_bot(i) = i == 1 ? tb_top_z + layer_gaps[0] : l_bot(i - 1) + layer_t + layer_gaps[i - 1];
function l_top(i) = l_bot(i) + layer_t;
xf = layer_cx + layer_l / 2;
xb = layer_cx - layer_l / 2;

// ---------- 시트 ----------
sht_t   = 1.0;                       // PP 시트 두께 [가정]
sht_yin = 70.2;                      // 옆 시트 안쪽 면 |y| (커버 옆판 바깥 70 + 0.2)
sht_xfr = xf + 10;                   // 앞 끝: 커버 옆판 위에 10mm 겹침
sht_xbk = xb - 38;                   // 뒤 시트 안쪽 면 (09 허브 뒷면 −36.2 + 여유)
sht_r   = 10;                        // 뒤 모서리 굽힘 안쪽 반지름
sht_z0  = l_bot(1) - 2;              // 커버와 같음
sht_z1  = l_top(4);
// 어깨 (조립 모델과 같은 식)
sh_ax_x = xb + 2 + nucleo_size[1] + 2 + sts_l / 2 - sts_shaft_x;
sh_ax_z = l_top(3) + sh_base_t + sts_w / 2;
lb = shoulder_lift_box();            // 05b 상자 (1축 축 기준): 시트 면(|y| 70~71)을 지나는 부분이 돌며 쓰는 반지름
notch_r = max([for (x = [lb[0][0], lb[0][0] + lb[1][0]], z = [lb[0][2], lb[0][2] + lb[1][2]]) norm([x, z])]) + 1.5;
// 스위치 (뒤, 허브 위) [가정] 토글 스위치 Ø12 구멍
sw_d = 12;  sw_y = 0;  sw_z = l_bot(3) - 10;
// 통풍 홈 (2층 오린 옆)
vent_x = [for (x = [xb + 22 : 8 : xb + 75]) x];  vent_z = [l_top(2) + 3, l_top(2) + 25];  vent_w = 4;

// 전개도 길이 (판 가운데 면 기준)
arc   = (sht_r + sht_t / 2) * PI / 2;
L_s   = sht_xfr - (sht_xbk + sht_r);          // 옆 곧은 부분
L_b   = 2 * (sht_yin - sht_r);                // 뒤 곧은 부분
L_all = 2 * L_s + 2 * arc + L_b;
function u_left(x) = sht_xfr - x;
function u_back(y) = L_s + arc + (sht_yin - sht_r - y);
function u_right(x) = L_s + 2 * arc + L_b + (x - (sht_xbk + sht_r));
bends = [L_s, L_s + arc, L_s + arc + L_b, L_s + 2 * arc + L_b];

// ---------- 11b 클립 ----------
// 서포트에 옆에서 눌러 끼우는 C자 고리 + 몸통 가운데 쪽 블록. 블록 바깥 면 = 시트 안쪽 면, M3 구멍(y)과 안쪽 면 너트 자리
clip_h   = min(layer_gaps[1], layer_gaps[3]) - 0.6;   // 35mm 틈 높이. 45mm 틈(2→3층)에서는 아래 판에 얹힘
ring_ri  = support_d / 2 + 0.15;
ring_ro  = ring_ri + 2.4;
ring_gap = support_d * 0.8;          // 끼우는 입구 (서포트 지름의 80%) [실측] 서포트 굵기
blk_x    = [2, 13];                  // 블록 x (서포트 가운데 기준, 몸통 가운데 쪽 +)
blk_y0   = -2;
pad_y    = sht_yin - support_y;      // 블록 바깥 면 (서포트 가운데 기준)
scr_x    = (blk_x[0] + blk_x[1]) / 2 + 1;
clip_sx  = [layer_cx + layer_l / 2 - support_inset, layer_cx - layer_l / 2 + support_inset];   // 앞, 뒤 서포트 x
// 앞 서포트: 1→2층, 2→3층 틈 (3→4층 틈은 어깨가 돌 때 05b가 지나는 자리라 피함). 뒤 서포트: 1→2층, 3→4층 틈
clip_z0s = [[l_top(1), l_top(2)], [l_top(1), l_top(3)]];
// 클립 자리 [x 서포트, 앞(1)/뒤(-1), |y| 부호, 아래 z]
clips = [for (i = [0 : 1], sy = [-1, 1], z = clip_z0s[i]) [clip_sx[i], i == 0 ? 1 : -1, sy, z + 0.3]];
function clips_list() = clips;
function clip_hole(cl) = [cl[0] - cl[1] * scr_x, cl[2] * sht_yin, cl[3] + clip_h / 2];   // 시트 나사 자리 [x, y, z]

module sheet_clip() {
    difference() {
        union() {
            cylinder(r = ring_ro, h = clip_h, $fn = 48);
            translate([blk_x[0], blk_y0, 0]) cube([blk_x[1] - blk_x[0], pad_y - blk_y0, clip_h]);
        }
        translate([0, 0, -1]) cylinder(r = ring_ri, h = clip_h + 2, $fn = 48);
        // 입구: 블록 반대쪽 (-x)
        translate([-ring_ro - 1, -ring_gap / 2, -1]) cube([ring_ro + 1, ring_gap, clip_h + 2]);
        // 시트 나사 M3 (y) + 안쪽 면 너트 자리
        translate([scr_x, 0, clip_h / 2]) {
            rotate([90, 0, 0]) teardrop_hole(m3_hole, 50);   // 세워 출력: 위(+z) 눈물방울
            translate([0, blk_y0 - 1, 0]) rotate([-90, 0, 0]) rotate([0, 0, 30]) cylinder(d = (m3_nut_af + c) / cos(30), h = m3_nut_h + 1.2, $fn = 6);
        }
    }
}

// 조립 자세의 클립 하나: 기본 자세는 블록 +x, 바깥 +y
module clip_placed(cl) {
    translate([cl[0], cl[2] * support_y, cl[3]])
        mirror([cl[1] > 0 ? 1 : 0, 0, 0]) mirror([0, cl[2] > 0 ? 0 : 1, 0]) sheet_clip();
}

// ---------- 시트 전개도 ----------
module sheet_flat() {
    difference() {
        translate([0, sht_z0]) square([L_all, sht_z1 - sht_z0]);
        // 어깨 홈 (위가 열린 U자), 양 옆
        for (u = [u_left(sh_ax_x), u_right(sh_ax_x)]) hull() {
            translate([u, sh_ax_z]) circle(r = notch_r, $fn = 64);
            translate([u - notch_r, sht_z1]) square([2 * notch_r, 1]);
        }
        // 클립 나사 구멍
        for (cl = clips) let(h = clip_hole(cl)) translate([cl[2] > 0 ? u_left(h[0]) : u_right(h[0]), h[2]]) circle(d = 3.4, $fn = 24);
        // 통풍 홈 (양 옆)
        for (x = vent_x, u = [u_left(x), u_right(x)]) hull() for (z = vent_z) translate([u, z]) circle(d = vent_w, $fn = 16);
        // 전원 스위치
        translate([u_back(sw_y), sw_z]) circle(d = sw_d, $fn = 48);
        // 굽힘 자리 표시: 위아래 끝의 작은 홈
        for (u = bends, z = [sht_z0, sht_z1]) translate([u, z]) circle(d = 2, $fn = 12);
    }
}

// ---------- 조립 자세 (3D) ----------
module sheet_piece(u0, u1) { linear_extrude(sht_t) intersection() { sheet_flat(); translate([u0, -1]) square([u1 - u0, 1000]); } }
module sheet_3d() {
    // 전개도 (u, z, 두께 w)를 옆·뒤 곧은 부분 자리로 옮김. 굽힘 부분은 따로 원호로
    multmatrix([[-1, 0, 0, sht_xfr], [0, 0, 1, sht_yin], [0, 1, 0, 0]]) sheet_piece(0, L_s);                                   // 왼쪽
    multmatrix([[0, 0, -1, sht_xbk], [-1, 0, 0, L_s + arc + sht_yin - sht_r], [0, 1, 0, 0]]) sheet_piece(L_s + arc, L_s + arc + L_b);   // 뒤
    multmatrix([[1, 0, 0, sht_xbk + sht_r - (L_s + 2 * arc + L_b)], [0, 0, -1, -sht_yin], [0, 1, 0, 0]]) sheet_piece(L_s + 2 * arc + L_b, L_all);   // 오른쪽
    for (s = [-1, 1]) mirror([0, s > 0 ? 0 : 1, 0])
        translate([sht_xbk + sht_r, sht_yin - sht_r, sht_z0]) rotate([0, 0, 90]) rotate_extrude(angle = 90, $fn = 24)
            translate([sht_r, 0]) square([sht_t, sht_z1 - sht_z0]);
}

// 조립 모델용 상자: 옆 3개(어깨 홈 앞·뒤·아래) x 2, 뒤 1개
function sheet_boxes() = concat(
    [for (s = [-1, 1]) each [
        [[sh_ax_x + notch_r, s > 0 ? sht_yin : -sht_yin - sht_t, sht_z0], [sht_xfr - sh_ax_x - notch_r, sht_t, sht_z1 - sht_z0]],
        [[sht_xbk + sht_r, s > 0 ? sht_yin : -sht_yin - sht_t, sht_z0], [sh_ax_x - notch_r - sht_xbk - sht_r, sht_t, sht_z1 - sht_z0]],
        [[sh_ax_x - notch_r, s > 0 ? sht_yin : -sht_yin - sht_t, sht_z0], [2 * notch_r, sht_t, sh_ax_z - notch_r - sht_z0]]]],
    [[[sht_xbk - sht_t, -(sht_yin - sht_r), sht_z0], [sht_t, 2 * (sht_yin - sht_r), sht_z1 - sht_z0]]]);
function clip_boxes() = [for (cl = clips) let(bx = cl[1] > 0 ? [cl[0] - blk_x[1], cl[0] - support_d / 2] : [cl[0] + support_d / 2, cl[0] + blk_x[1]])   // 블록만 (고리는 서포트와 겹쳐 뺌)
    [[bx[0], cl[2] > 0 ? support_y + blk_y0 : -sht_yin, cl[3]], [bx[1] - bx[0], sht_yin - support_y - blk_y0, clip_h]]];
function sheet_outer_y() = sht_yin + sht_t;
function sheet_z() = [sht_z0, sht_z1];
function sheet_notch() = [sh_ax_x, sh_ax_z, notch_r];
function sheet_size() = [L_all, sht_z1 - sht_z0];

assert(sh_ax_z + notch_r < sht_z1 + notch_r, "11 어깨 홈 계산 오류");
assert(pad_y > ring_ro, "11b 블록이 고리 안에 있습니다");
for (cl = clips) let(h = clip_hole(cl)) assert(norm([h[0] - sh_ax_x, h[2] - sh_ax_z]) > notch_r + 8, "11 시트 나사 구멍이 어깨 홈에 너무 가깝습니다");
for (cl = clips) let(h = clip_hole(cl)) for (x = vent_x) assert(abs(h[0] - x) > 4 || h[2] < vent_z[0] - 4 || h[2] > vent_z[1] + 4, "11 시트 나사 구멍이 통풍 홈에 닿습니다");

if (part == "clip") for (i = [0 : 7]) translate([(i % 4) * 30, floor(i / 4) * 25, 0]) sheet_clip();
else if (part == "sheet") translate([0, -sht_z0]) sheet_flat();
else { color("white", 0.5) sheet_3d(); color("khaki") for (cl = clips) clip_placed(cl); }
echo(str("11 몸통 시트: 전개 ", round(L_all), " x ", sht_z1 - sht_z0, "mm, PP ", sht_t, "mm. 굽힘 자리 u = ", [for (b = bends) round(b * 10) / 10],
         " / 어깨 홈 반지름 ", round(notch_r * 10) / 10, " / 11b 클립 8개, 시트 나사 M3x10 + 너트 8개"));
