// 12 머리 뒤 시트 (PP 1mm, 전개도)
// 06 머리 프레임 앞판 뒤를 PP 시트 한 장으로 두른다: 옆(리브 바깥 면) → 뒤 모서리 2곳 굽힘 → 뒤판, 뒤판 위 끝에서 접어 윗판.
// - 옆: 앞판 높이 그대로. 앞 끝 = 앞판 앞면. 리브에 M2x8 + 너트 2개씩 (06 리브 구멍).
// - 뒤판: 아래는 비움 (목·끄덕임 서보가 지나고 케이블이 나감). 아래 끝 높이는 끄덕임 검사로 정함 (assembly 콘솔 "끄덕임").
// - 윗판: 뒤판 위 끝에서 앞으로 접어 앞판 위 끝에 양면테이프. 뒤 모서리는 옆 굽힘에 맞춰 둥글게 (뒤판 곧은 부분에서만 접힘).
// 좌표: 끄덕임 축 = 원점 (06과 같음). 전개도: u = 왼쪽 앞 끝에서 시트를 따라 잰 길이, v = 높이 z
include <../params.scad>
use <06_head_frame.scad>

part = "sheet";      // "sheet" = 전개도 (2D, DXF로 내보냄), "asm" = 조립 자세 (3D)

hs_t   = 1.0;                         // PP 두께 [가정]
hs_yin = head_half_w();               // 옆 시트 안쪽 면 = 리브 바깥 면
hs_xfr = head_x_front();              // 앞 끝 = 앞판 앞면
hs_xbk = head_x_back() - 5;           // 뒤판 안쪽 면: 선반 뒤 끝·팔보다 5 뒤
hs_r   = 10;                          // 뒤 모서리 굽힘 안쪽 반지름
hs_z0  = head_z_range()[0];
hs_z1  = head_z_range()[1];
hs_zb  = 25;                          // 뒤판 아래 끝 (축 위). 끄덕임 검사: 15 → 위로 7°, 20 → 20°, 25 → 30°
hs_step_r = 6;                        // 옆 → 뒤판 아래 끝 계단 둥글기
lid_len = hs_xfr - hs_xbk;            // 윗판 길이 (뒤판 → 앞판 앞면)

arc   = (hs_r + hs_t / 2) * PI / 2;
L_s   = hs_xfr - (hs_xbk + hs_r);
L_b   = 2 * (hs_yin - hs_r);
L_all = 2 * L_s + 2 * arc + L_b;
u_mid = L_all / 2;
bends = [L_s, L_s + arc, L_s + arc + L_b, L_s + 2 * arc + L_b];

module head_sheet_flat() {
    difference() {
        union() {
            // 옆 (앞판 높이 그대로)
            for (u0 = [0, L_all - L_s]) translate([u0, hs_z0]) square([L_s, hs_z1 - hs_z0]);
            // 굽힘 + 뒤판 (아래 끝 hs_zb)
            translate([L_s - 1, hs_zb]) square([2 * arc + L_b + 2, hs_z1 - hs_zb]);
            // 옆 → 뒤판 아래 끝 계단 모서리 둥글게 (안쪽 오목)
            for (s = [-1, 1]) translate([u_mid + s * (u_mid - L_s), hs_zb]) mirror([s > 0 ? 1 : 0, 0])
                difference() { translate([0, -hs_step_r]) square([hs_step_r, hs_step_r]); translate([hs_step_r, -hs_step_r]) circle(r = hs_step_r, $fn = 32); }
            // 윗판: 폭 = 바깥 폭, 뒤 모서리는 굽힘 바깥 반지름으로 둥글게
            translate([u_mid, hs_z1]) hull() {
                for (s = [-1, 1]) translate([s * (hs_yin + hs_t - hs_r - hs_t), hs_r + hs_t]) circle(r = hs_r + hs_t, $fn = 48);
                translate([-(hs_yin + hs_t), lid_len - 1]) square([2 * (hs_yin + hs_t), 1]);
            }
        }
        // 리브 M2 구멍
        for (h = head_rib_holes(), u = [hs_xfr - h[0], L_all - (hs_xfr - h[0])]) translate([u, h[1]]) circle(d = m2_hole, $fn = 16);
        // 굽힘 표시 (아래 끝·윗 끝 반원 홈). 윗판 접는 선은 양 끝 홈
        for (u = bends) translate([u, hs_z1 - 0.01]) circle(d = 2, $fn = 12);
        for (u = bends) translate([u, hs_zb]) circle(d = 2, $fn = 12);
        for (s = [-1, 1]) translate([u_mid + s * L_b / 2, hs_z1]) circle(d = 1.2, $fn = 12);
    }
}

// ---------- 조립 자세 (3D, 윗판 접음) ----------
module hs_piece(u0, u1, v0 = -1000, v1 = 1000) { linear_extrude(hs_t) intersection() { head_sheet_flat(); translate([u0, v0]) square([u1 - u0, v1 - v0]); } }
module head_sheet_3d() {
    multmatrix([[-1, 0, 0, hs_xfr], [0, 0, 1, hs_yin], [0, 1, 0, 0]]) hs_piece(0, L_s);
    multmatrix([[0, 0, -1, hs_xbk], [-1, 0, 0, u_mid], [0, 1, 0, 0]]) hs_piece(L_s + arc, L_s + arc + L_b, -1000, hs_z1);
    multmatrix([[1, 0, 0, hs_xbk + hs_r - (L_s + 2 * arc + L_b)], [0, 0, -1, -hs_yin], [0, 1, 0, 0]]) hs_piece(L_all - L_s, L_all);
    for (s = [-1, 1]) mirror([0, s > 0 ? 0 : 1, 0])
        translate([hs_xbk + hs_r, hs_yin - hs_r, hs_zb]) rotate([0, 0, 90]) rotate_extrude(angle = 90, $fn = 24) translate([hs_r, 0]) square([hs_t, hs_z1 - hs_zb]);
    // 윗판: 전개도 v(z1 →) = 뒤에서 앞으로 x
    multmatrix([[0, 1, 0, hs_xbk - hs_t - hs_z1], [-1, 0, 0, u_mid], [0, 0, 1, hs_z1]]) hs_piece(-1000, 1000, hs_z1, 1000);
}

// 조립·끄덕임 검사용
function head_sheet_boxes() = [
    [[hs_xbk + hs_r, hs_yin, hs_z0], [hs_xfr - hs_xbk - hs_r, hs_t, hs_z1 - hs_z0]],
    [[hs_xbk + hs_r, -hs_yin - hs_t, hs_z0], [hs_xfr - hs_xbk - hs_r, hs_t, hs_z1 - hs_z0]],
    [[hs_xbk - hs_t, -hs_yin, hs_zb], [hs_r + hs_t, 2 * hs_yin, hs_z1 - hs_zb]],
    [[hs_xbk - hs_t, -hs_yin - hs_t, hs_z1], [hs_xfr - hs_xbk + hs_t, 2 * (hs_yin + hs_t), hs_t]]];
// 끄덕임 때 볼 바깥 점 [x, z, |y| 최소]: 옆 아래 끝(앞 → 뒤), 뒤판 아래 끝, 굽힘 아래 끝
function head_sheet_pts() = concat(
    [for (x = [hs_xbk + hs_r : 5 : hs_xfr]) [x, hs_z0, hs_yin]],
    [for (y = [0, hs_yin - hs_r]) [hs_xbk - hs_t, hs_zb, y]],
    [for (a = [0 : 15 : 90]) [hs_xbk + hs_r - (hs_r + hs_t) * sin(a), hs_zb, hs_yin - hs_r + (hs_r + hs_t) * cos(a) - hs_t]]);
function head_sheet_size() = [L_all, hs_z1 - hs_z0 + lid_len + hs_r];

if (part == "sheet") head_sheet_flat();
else color("white", 0.6) head_sheet_3d();
echo(str("12 머리 뒤 시트: 전개 ", round(L_all), " x ", round(hs_z1 - hs_z0 + lid_len), "mm (윗판 포함), PP ", hs_t, "mm. 굽힘 u = ", [for (b = bends) round(b * 10) / 10],
         ", 윗판 접는 선 v = ", round(hs_z1 * 10) / 10, " / 리브에 M2x8 + 너트 4개, 윗판은 앞판 위 끝에 양면테이프"));
