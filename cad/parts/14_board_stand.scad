// 14 MPR121 세움 받침 (PLA): 2층에 MPR121 터치 보드를 세워 잡는다.
// (12/03 수정, 이슈 #11) 서보 어댑터는 커넥터가 막혀 16 거치판(몸통 뒤)으로 옮김. 여기는 MPR121만.
// MPR121은 핀 헤더 없이 선을 패드에 바로 납땜한다 (긴 변 한쪽 = 전극 0~11, 반대 = 3.3V·IRQ·SCL·SDA·ADD·GND).
//   아래 패드 줄 높이(바닥 위 5mm)는 홈 기둥을 넓혀 납땜 자리를 비움. 위 줄은 기둥(20)보다 위.
// 2층은 앞뒤로 빠듯하다: 뒤는 01 오린 스페이서(층 앞 끝 −39), 앞은 08a 스피커 받침 발 가로대(−24 ~ −18).
// 그래서 뒤판·스탠드오프 없이 보드 양 옆 끝을 홈 기둥(카드 가이드)에 위에서 꽂는다. 보드에는 아무것도 붙이지 않는다.
// 판 고정: 08a 가로대 위로 다리를 넘겨 그 앞(08a 옆벽 사이)의 혀에 M3x16 + 와셔 1개 (x 10mm 긴 홈, 위에서 볼트, 너트는 판 아래).
//   돌지 않는 건 바닥판이 스페이서와 가로대 사이(각 0.5)에 끼어서.
// 보드 치수 [가정]: MPR121 30 x 25, 부품 두께 3. PCB 1.6, 부품은 앞(+x)을 봄. 실물 오면 홈 위치 확인.
// 좌표: 원점 = 2층 앞 끝(판 몸체) · 로봇 가운데 · 2층 윗면, x 앞, y 왼쪽, z 위
include <../params.scad>
use <../lib/common.scad>

part = "print";      // "print" / "asm"
show_dummy = false;

c = fit_clear;
base_t = 2;
x_b0 = -38.5;  x_b1 = -24.5;        // 바닥판 앞뒤 (스페이서 −39, 가로대 −24)
pcb_t = 1.6;
x_pcb = x_b0 + 2.5;                  // PCB 뒷면 (뒷면 납땜 자리 여유)
post_h = 20;  post_w = 3;  groove_d = 1.5;
post_x1 = x_pcb + pcb_t + 1.5 + 0.4; // 기둥 앞면
// 보드: [이름, y 가운데, 폭, 높이, 두께]
boards = [["MPR121", 12, mpr121_size[0], mpr121_size[1], mpr121_size[2]]];
pad_z = 5;                           // 아래 패드 줄 납땜 자리 높이 (보드 아래 끝 위)
by0 = boards[0][1] - boards[0][2] / 2 - c - post_w;  by1 = boards[0][1] + boards[0][2] / 2 + c + post_w;   // 바닥판 y
// 08a 가로대 넘는 다리와 혀
cb_x = [-24, -18];  cb_h = 3;       // 08a 가로대 (발 두께 3) — 08 파일과 같은 값
leg_t = 1.7;  br_t = 3;
x_l0 = cb_x[0] - c - leg_t;  x_l1 = cb_x[1] + c + leg_t;
tg_y = [-2, 21.5];                   // 혀 y (08a 옆벽 22.6 안)
tg_t = 4;  tg_x1 = -0.5;   // 혀 앞 끝 (층 앞 끝 바로 안)
slot_l = 10;                         // 긴 홈 이동 거리: 10 + 격자 구멍 Ø6 유격 2.7 > 격자 12
bolt = [(cb_x[1] + c + leg_t + tg_x1) / 2, 12];   // 볼트 긴 홈 가운데 [x, y] (y 격자 12의 배수)

function board_boxes() = [for (b = boards) [[x_pcb, b[1] - b[2] / 2, base_t], [b[4], b[2], b[3]]]];
function board_names() = [for (b = boards) b[0]];
function stand_boxes() = concat(
    [[[x_b0, by0, 0], [x_b1 - x_b0, by1 - by0, base_t]]],
    [for (b = boards, s = [-1, 1]) [[x_b0, s > 0 ? b[1] + b[2] / 2 + c : b[1] - b[2] / 2 - c - post_w, base_t], [post_x1 - x_b0, post_w, post_h]]],
    [[[x_l0, tg_y[0], 0], [tg_x1 - x_l0, tg_y[1] - tg_y[0], cb_h + c + br_t]]]);

module board_stand() {
    difference() {
        union() {
            // 바닥판 (보드 y 끝 + 기둥까지)
            translate([x_b0, by0, 0]) rounded_box_xy([x_b1 - x_b0, by1 - by0, base_t]);
            // 홈 기둥 (보드 양 끝)
            for (b = boards, s = [-1, 1]) {
                ye = b[1] + s * (b[2] / 2 + c);            // 홈 바닥 (보드 끝 + 여유)
                translate([x_b0, s > 0 ? ye - groove_d : ye - post_w, 0]) cube([post_x1 - x_b0, post_w + groove_d, base_t + post_h]);
            }
            // 가로대 넘는 다리: 뒤 다리 → 다리 윗판 → 앞 다리 → 혀
            translate([x_l0, tg_y[0], 0]) cube([leg_t, tg_y[1] - tg_y[0], cb_h + c + br_t]);
            translate([x_l0, tg_y[0], cb_h + c]) cube([x_l1 - x_l0, tg_y[1] - tg_y[0], br_t]);
            translate([x_l1 - leg_t, tg_y[0], 0]) cube([tg_x1 - (x_l1 - leg_t), tg_y[1] - tg_y[0], tg_t]);
            translate([x_l1 - leg_t, tg_y[0], 0]) cube([leg_t, tg_y[1] - tg_y[0], cb_h + c + br_t]);
            translate([x_b1 - 1, tg_y[0], 0]) cube([x_l0 - x_b1 + 1.01, tg_y[1] - tg_y[0], base_t]);
        }
        // PCB 홈 (위에서 꽂음, 기둥 안쪽 면에 x 폭 pcb+0.4)
        for (b = boards, s = [-1, 1]) let(ye = b[1] + s * (b[2] / 2 + c))
            translate([x_pcb - 0.2, s > 0 ? ye - groove_d - 1 : ye, base_t]) cube([pcb_t + 0.4, groove_d + 1, post_h + 1]);
        // 아래 패드 줄 높이: 홈을 앞뒤로 넓혀 양 끝 패드 납땜 자리를 비움
        for (b = boards, s = [-1, 1]) let(ye = b[1] + s * (b[2] / 2 + c))
            translate([x_pcb - 1.2, s > 0 ? ye - groove_d - 1 : ye, base_t - 0.01]) cube([pcb_t + 2.4, groove_d + 1, pad_z]);
        // 혀 M3 긴 홈 (볼트는 위에서 + 와셔, 너트는 2층 판 아래)
        translate([bolt[0], bolt[1], 0]) hull() for (dx = [-1, 1] * slot_l / 2) translate([dx, 0, -1]) cylinder(d = m3_hole, h = tg_t + 2, $fn = 20);
    }
}

module rounded_box_xy(s, r = 2) { hull() for (x = [r, s[0] - r], y = [r, s[1] - r]) translate([x, y, 0]) cylinder(r = r, h = s[2], $fn = 16); }

assert(x_b0 >= -38.9, "14 바닥판이 오린 스페이서에 닿습니다");
assert(x_pcb + pcb_t + 8 < x_l0, "14 다리가 MPR121 앞 납땜·선 자리(8mm)를 막습니다");
assert(tg_y[0] >= by0 && tg_y[1] <= by1, "14 혀가 바닥판 폭 밖입니다");
assert(tg_y[1] < speaker_size[0] / 2 + c, "14 혀가 08a 옆벽에 닿습니다");
assert(bolt[0] + slot_l / 2 + m3_hole / 2 + 0.8 <= tg_x1 && bolt[0] - slot_l / 2 - m3_hole / 2 - 0.8 >= x_l1, "14 볼트 홈이 혀 밖으로 나갑니다");

if (part == "print") board_stand();
else {
    color("khaki") board_stand();
    if (show_dummy) {
        for (b = board_boxes()) color("teal", 0.6) translate(b[0]) cube(b[1]);
        color("khaki", 0.4) translate([cb_x[0], -42, 0]) cube([cb_x[1] - cb_x[0], 84, cb_h]);
        color("lightsteelblue", 0.5) translate([-64, -61.5, -layer_t]) cube([64, 123, layer_t]);
    }
}
echo(str("14 MPR121 세움 받침: ", x_b1 - x_b0, " x ", by1 - by0, " x ", base_t + post_h, "mm (바닥 출력), 판 고정 M3x16 + 와셔 + 너트 1개 (08a 가로대 앞)"));
