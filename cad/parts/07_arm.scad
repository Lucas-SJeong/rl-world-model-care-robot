// 07 팔 L·R (PLA). R은 L의 거울상
// 어깨 2축 서보(05b에 세워 있음, 출력면 앞 +x)의 출력 혼과 보조 혼에 U자로 붙어 아래로 매달린다.
// 팔을 옆으로 벌리면(축 x) U자 아래 가로대가 서보 몸체 아래 끝을 돌아 지나간다 → 가로대는 축에서 rot_r보다 멀리.
// 조립: 2축 서보를 05b에 고정한 뒤, 앞뒤 판을 혼에 M3x6 4개씩 (나사 머리는 바깥).
// 좌표: 2축 출력축 = 원점, x 앞, y 바깥(L은 +y), z 위. 팔을 벌리지 않은 상태(바로 아래로 매달림)
// 출력: 바깥 면(+y)을 바닥에. 판·가로대·몸통이 모두 같은 바닥면에서 선다. 혼 구멍은 눈물방울
include <../params.scad>
use <../lib/common.scad>
use <../lib/dummies.scad>

part = "print";      // "print" = L·R 출력 배치, "L" = 조립 위치의 L
show_dummy = false;

plate_t = 4;         // 혼 판 두께. 혼 나사 M3 = plate_t + 2 → M3x6
root_w  = 20;        // 혼 판 폭 (y). 혼 지름과 같음
bar_t   = 5;         // U자 가로대 두께
body_t  = arm_size[1];   // 몸통 두께 (y), 바깥 면이 혼 판 바깥 면과 같음 (출력 바닥)
body_w  = arm_size[0];   // 몸통 폭 (x)
tip_r   = body_w / 2;
rail    = 6;         // 몸통 살빼기 구멍 양옆 남길 폭
// 팔을 벌릴 때 2축 서보 몸체 아래 끝 모서리가 지나는 반지름 (몸체 폭 반, 축 → 아래 끝) + 여유
rot_r   = norm([sts_w / 2, sts_l / 2 - sts_shaft_x]) + 1;

// 혼 판 위쪽 반지름: 혼(r10)은 덮고, 2축 서보 뒷면 커넥터 아래 끝(축에서 위로 sts_shaft_x - sts_conn_x - 폭/2 = 11.1)보다 작게
top_r   = min(sts_horn_d / 2 + 0.5, sts_shaft_x - sts_conn_x - sts_conn_w / 2 - 0.5);
x_in  = sts_horn_z1;                 // 혼 바깥면 |x|
x_out = x_in + plate_t;
y_out = root_w / 2;                  // 바깥 면
z_bar = -rot_r;                      // 가로대 윗면
z_tip = -arm_len;

// 조립 모델용
function arm_box() = [[-x_out, y_out - root_w, z_tip], [2 * x_out, root_w, top_r - z_tip]];
// 안쪽 끝 점들 [y, z]: 팔을 안으로 접을 때 층 판에 먼저 닿는 쪽
function arm_inner_pts() = [[y_out - root_w, 0], [y_out - root_w, z_bar - bar_t], [y_out - body_t, z_bar - bar_t], [y_out - body_t, z_tip + tip_r], [y_out - body_t, z_tip]];
function arm_tip_z() = z_tip;

module td_along_x(d, t = 20) { rotate([0, 90, 0]) rotate([0, 0, 180]) teardrop_hole(d, t); }   // 출력 위 = -y

module arm() {
    difference() {
        union() {
            // 앞뒤 혼 판: 위쪽은 축 둘레 반지름 top_r 원호 (벌릴 때 뒷면 커넥터 아래 끝보다 안쪽)
            for (s = [-1, 1]) translate([s > 0 ? x_in : -x_out, 0, 0]) rotate([90, 0, 90]) linear_extrude(plate_t)
                intersection() {
                    hull() { circle(r = top_r); translate([y_out - root_w, z_bar - bar_t]) square([root_w, 1]); }
                    translate([y_out - root_w, z_bar - bar_t]) square([root_w, top_r - z_bar + bar_t]);
                }
            // U자 가로대
            translate([-x_out, y_out - root_w, z_bar - bar_t]) cube([2 * x_out, root_w, bar_t]);
            // 몸통: 가로대 → 팔 끝 (둥근 끝)
            translate([0, y_out, 0]) rotate([90, 0, 0]) linear_extrude(body_t) hull() {
                translate([-body_w / 2, z_bar - bar_t]) square([body_w, 1]);
                translate([0, z_tip + tip_r]) circle(r = tip_r);
            }
            // 가로대와 몸통 사이 보강 (몸통 폭 → U자 폭)
            translate([0, y_out, 0]) rotate([90, 0, 0]) linear_extrude(body_t)
                polygon([[-x_out, z_bar - bar_t], [x_out, z_bar - bar_t], [body_w / 2, z_bar - bar_t - 12], [-body_w / 2, z_bar - bar_t - 12]]);
        }
        // 살빼기 구멍 (y 관통)
        translate([0, y_out + 1, 0]) rotate([90, 0, 0]) linear_extrude(body_t + 2) hull() {
            translate([0, z_bar - bar_t - 20]) circle(r = body_w / 2 - rail);
            translate([0, z_tip + tip_r + 4]) circle(r = body_w / 2 - rail);
        }
        // 혼 M3 4개 + 가운데 나사 머리 자리 (앞 = 출력 혼, 뒤 = 보조 혼)
        for (s = [-1, 1]) {
            for (i = [-1, 1], j = [-1, 1]) translate([s * (x_in + plate_t / 2), i * sts_horn_sq / 2, j * sts_horn_sq / 2]) td_along_x(sts_horn_screw_hole, plate_t + 2);
            translate([s * (x_in + plate_t / 2), 0, 0]) td_along_x(sts_horn_center_d, plate_t + 2);
        }
    }
}

module arm_print() {
    // 바깥 면(+y)이 바닥
    for (m = [0, 1]) translate([m * 60, 0, y_out]) rotate([-90, 0, 0]) mirror([m, 0, 0]) arm();
}

assert(z_tip + tip_r < z_bar - bar_t - 20, "팔이 너무 짧습니다");

if (part == "print") arm_print();
else arm();
if (show_dummy && part != "print") translate([0, 0, sts_shaft_x]) rotate([0, 90, 0]) dummy_sts3215_full();
echo(str("07 팔: ", 2 * x_out, " x ", root_w, " x ", top_r - z_tip, "mm, 혼 고정 M3 x ", plate_t + 2, "mm 8개. 가로대는 축에서 ", rot_r, "mm (벌릴 때 서보 아래 모서리 지남). 각 L·R"));
