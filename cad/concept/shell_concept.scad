// 겉모양 개념 모델 (출력하지 않음, 모양 비교용)
// 흰 매끈한 몸통 + 검은 얼굴 판(화면·카메라를 덮음) + 노 모양 팔 덮개 + 어깨 덮개.
// variant "A" = 몸통 단면 둥근 사각, "B" = 앞이 볼록한 타원 코.
// 치수는 조립 모델(assembly.scad)에서 뽑은 값을 손으로 옮겼다. 확정되면 각 부품(10·11·06·12·07)에 반영한다.
// 좌표: base_link (x 앞, y 왼쪽, z 위)
include <../params.scad>
use <../lib/dummies.scad>

variant = "A";      // "A" / "B"
show_head = true;   // 위에서 볼 때 끄면 몸통 단면이 보임
$fn = 48;

white = [0.97, 0.97, 0.96];
black = [0.07, 0.07, 0.09];
glow  = [0.45, 0.88, 1.0];

// ---------- 조립 모델 값 ----------
body_x0 = -183;  body_x1A = 34;        // 몸통 뒤 끝 (시트 뒤 −181), 앞 끝 A (커버 앞 30.9)
body_hw = 73;                           // 몸통 폭 반 (팔 안쪽 면 |y| 75.5 안)
body_z0 = 145;   body_z1 = 304;         // 라이다 윗면 141 위 ~ 4층 윗면 300
body_r  = 30;                           // 몸통 모서리 둥글기 (위아래 테두리)
plan_r  = 32;                           // 단면 모서리 반지름
noseB_x0 = -20;  noseB_tip = 46;        // B 타원 코: 시작 x, 앞 끝 x
neck_x  = -30.1;
head = [[-50, -65, 340], [17, 65, 457]];   // 머리 껍데기 [최소, 최대] (06 머리 + 12 시트 바깥)
head_r = 30;
lift = [-58.8, 85.5, 251.4];             // 어깨 2축 축 (팔이 매달리는 곳)
arm_tip_z = 141;

// ---------- 몸통 ----------
module plan(v) {
    if (v == "A") hull() for (x = [body_x0 + plan_r, body_x1A - plan_r], s = [-1, 1]) translate([x, s * (body_hw - plan_r)]) circle(plan_r);
    else hull() {
        for (s = [-1, 1]) translate([body_x0 + plan_r, s * (body_hw - plan_r)]) circle(plan_r);
        translate([noseB_x0, 0]) scale([noseB_tip - noseB_x0, body_hw]) circle(1, $fn = 96);
    }
}
module body(v) {
    // 볼록한 단면이라 hull로 위아래 테두리를 둥글린다
    hull() {
        translate([0, 0, body_z0 + body_r]) linear_extrude(body_z1 - body_z0 - 2 * body_r) plan(v);
        for (z = [body_z0 + body_r, body_z1 - body_r]) translate([0, 0, z])
            linear_extrude(0.01) offset(delta = -body_r) plan(v);
        for (z = [body_z0 + body_r * 0.3, body_z1 - body_r * 0.3]) translate([0, 0, z])
            linear_extrude(0.01) offset(delta = -body_r * 0.29) plan(v);
    }
}

// ---------- 머리 ----------
module head_shell(grow = 0) {
    hull() for (x = [head[0][0] + head_r, head[1][0] - head_r], y = [head[0][1] + head_r, head[1][1] - head_r], z = [head[0][2] + head_r, head[1][2] - head_r])
        translate([x, y, z]) sphere(head_r + grow);
}
// 검은 얼굴 판: 머리 앞쪽 곡면을 그대로 덮는 껍질 (화면 + D435 창)
face_hw = 55;  face_z = [346, 452];  face_r = 30;
module face() {
    intersection() {
        difference() { head_shell(0.8); head_shell(-0.5); }
        translate([head[1][0] - 40, 0, 0]) rotate([90, 0, 90]) linear_extrude(60)
            hull() for (y = [-face_hw + face_r, face_hw - face_r], z = [face_z[0] + face_r, face_z[1] - face_r]) translate([y, z]) circle(face_r);
    }
}
// 화면 눈 (그림만): 둥근 세로 알약 두 개
module eyes() {
    for (s = [-1, 1]) translate([head[1][0] + 0.2, s * 24, 392]) rotate([0, 90, 0])
        linear_extrude(1.2) hull() for (z = [-11, 11]) translate([z, 0]) circle(10);
}

// ---------- 팔·어깨 ----------
module arm_paddle(s) {
    // 잎 모양 덮개: 위(어깨 2축 서보까지 덮음)는 둥글고, 아래로 넓어졌다 끝이 둥글게 모임. y 두께 24 (안 팔 20 + 2)
    translate([lift[0], s * lift[1], 0]) hull() {
        translate([0, 0, lift[2] + 4]) scale([24, 13, 24]) sphere(1);
        translate([0, 0, arm_tip_z + 34]) scale([27, 12, 34]) sphere(1);
    }
}

// ---------- 그리기 ----------
dummy_waffle_pi();
color(white) body(variant);
color(black * 3) translate([neck_x, 0, body_z1 - 12]) cylinder(d = 46, h = head[0][2] - body_z1 + 20);   // 목 (짙은 회색)
if (show_head) {
color(white) head_shell();
color(black) face();
color(glow) eyes();
}
for (s = [-1, 1]) color(white) arm_paddle(s);


echo(str("겉모양 개념 ", variant, ": 몸통 앞 끝 x ", variant == "A" ? body_x1A : noseB_tip, ", 폭 ", 2 * body_hw, ", 높이 ", body_z1 - body_z0));
