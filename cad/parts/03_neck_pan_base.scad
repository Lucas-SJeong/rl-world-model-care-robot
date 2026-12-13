// 03 목 좌우 받침 (PLA)
// 맨 위층 와플 플레이트에 M3 볼트 2개로 고정하고, 목 좌우(pan) 서보를 출력축이 위로 오게 세워 받친다.
// 서보는 아랫면 케이스 구멍 4개에 동봉 M2 나사를 받침 아래에서 넣어 고정한다 (로봇에 올리기 전에 조립).
// 서보 아랫면의 커넥터·보조축 자리는 뚫어 두고, 케이블은 받침 아래 빈 공간을 지나 뒤쪽 창으로 뺀다.
// 좌표: 출력축 = 원점, 받침 바닥 z=0, 서보 길이 방향 = x (조립 때 좌우 방향으로 돌려 놓음).
include <../params.scad>
use <../lib/common.scad>
use <../lib/dummies.scad>

show_dummy = false;

base_t    = 4;     // 바닥판 두께
gap_under = 8;     // 데크 아래 케이블 공간 (커넥터 5mm + 꺾임)
deck_t    = 3;     // 서보가 앉는 데크 두께. M2 나사 길이 = deck_t + 3 → M2x6
lip_h     = 8;     // 데크 위로 서보를 감싸는 벽 높이
bolt_x    = [-48, 24];  // 와플 플레이트 M3 볼트 위치 (12mm 격자 6칸 간격)
end_len   = 6;     // 볼트 구멍 바깥 여유

c  = fit_clear;
z_s = base_t + gap_under + deck_t;          // 서보 아랫면 높이
sx = -sts_shaft_x;                          // 서보 몸체 가운데 x
in_x0 = sx - sts_l / 2 - c;  in_x1 = sx + sts_l / 2 + c;
in_w  = sts_w + 2 * c;
out_w = in_w + 2 * wall;
plate_x0 = bolt_x[0] - end_len;  plate_x1 = bolt_x[1] + end_len;
case_screw_len = deck_t + 3;

// 조립 모델용 값
function neck_pan_servo_z() = z_s;                         // 서보 아랫면 높이
function neck_pan_top() = z_s + sts_t / 2 + sts_horn_z1;   // 혼 윗면 높이 (끄덕임 브래킷 바닥)
function neck_pan_box() = [[plate_x0, -out_w / 2], [plate_x1 - plate_x0, out_w, z_s + lip_h]];

module neck_pan_base() {
    difference() {
        union() {
            // 바닥판
            translate([plate_x0, -out_w / 2, 0]) cube([plate_x1 - plate_x0, out_w, base_t]);
            // 둘레 벽 (바닥판 → 데크 위 lip_h)
            difference() {
                translate([in_x0 - wall, -out_w / 2, 0]) cube([in_x1 - in_x0 + 2 * wall, out_w, z_s + lip_h]);
                translate([in_x0, -in_w / 2, base_t]) cube([in_x1 - in_x0, in_w, 100]);
            }
            // 데크
            translate([in_x0, -in_w / 2, z_s - deck_t]) cube([in_x1 - in_x0, in_w, deck_t]);
        }
        // 데크: 커넥터 자리
        translate([sx + sts_conn_x - sts_conn_w / 2 - 1, -sts_conn_y - 1, z_s - deck_t - 1])
            cube([sts_conn_w + 2, 2 * sts_conn_y + 2, deck_t + 2]);
        // 데크: 축 테두리·보조축 자리
        translate([0, 0, z_s - deck_t - 1]) cylinder(d = sts_collar_d + 0.4, h = deck_t + 2);
        // 데크: 서보 고정 M2 구멍 + 바닥판에 드라이버 구멍
        for (h = sts_case_holes_bot) translate([sx + h[0], h[1], 0]) {
            hole(sts_case_screw_hole);
            translate([0, 0, -1]) cylinder(d = 6, h = base_t + 2);
        }
        // 케이블 창: 데크 아래, 뒤쪽(-x) 끝 벽
        translate([in_x0 - wall - 1, -in_w / 2 + 2, base_t]) cube([wall + 2, in_w - 4, gap_under - 0.5]);
        // 와플 플레이트 볼트 (x 방향 긴 홈으로 격자 오차 흡수)
        for (x = bolt_x) translate([x, 0, 0]) slot(waffle_tab_hole_d + 0.1, 3);
        // 케이블 타이 구멍 2개 (뒤쪽 바닥판)
        for (s = [-1, 1]) translate([bolt_x[0] + 8, s * 7.5, 0]) cube([3, 5, 20], center = true);
    }
}

assert(z_s - deck_t - base_t >= sts_conn_h, "커넥터가 바닥판에 닿습니다");
neck_pan_base();
if (show_dummy) translate([sx, 0, z_s + sts_t / 2]) dummy_sts3215_full(idler = false);
echo(str("03 목 좌우 받침: 서보 고정 M2 x ", case_screw_len, "mm 4개 (동봉 나사, 실물 길이 확인), 플레이트 고정 M3 x ", base_t + waffle_thick + 4, "mm + 너트 2개"));
