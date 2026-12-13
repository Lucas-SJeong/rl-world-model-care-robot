// 공용 모양 모듈
include <../params.scad>

$fn = 48;

// 모서리가 둥근 상자 (바닥 z=0, 가운데 정렬)
module rounded_box(size, r = 2) {
    r2 = min(r, size[0] / 2, size[1] / 2);
    linear_extrude(size[2])
        offset(r2) square([size[0] - 2 * r2, size[1] - 2 * r2], center = true);
}

// 관통 구멍 (z 방향, 두께 t를 넉넉히 뚫는다)
module hole(d, t = 50) {
    translate([0, 0, -t / 2]) cylinder(d = d, h = t);
}

// 긴 홈 (x 방향 길이 len, 구멍 지름 d)
module slot(d, len, t = 50) {
    hull() {
        translate([-len / 2, 0, 0]) hole(d, t);
        translate([ len / 2, 0, 0]) hole(d, t);
    }
}

// 카운터보어 (나사 머리가 들어갈 자리, 윗면 z=top에서 깊이 depth)
module counterbore(top, depth, d = m3_head_d + 0.4) {
    translate([0, 0, top - depth]) cylinder(d = d, h = depth + 1);
}

// 와플 플레이트에 고정하는 구멍 배열
// nx × ny 개 구멍을 플레이트 간격으로 배치. 구멍은 x 방향 긴 홈으로 만들어 간격 오차를 흡수한다.
module waffle_holes(nx, ny, slot_len = 2) {
    for (i = [0 : nx - 1], j = [0 : ny - 1])
        translate([(i - (nx - 1) / 2) * waffle_pitch_x,
                   (j - (ny - 1) / 2) * waffle_pitch_y, 0])
            slot(m3_hole, slot_len);
}

// 가로 구멍용 눈물방울 구멍 (z 방향 기둥 모양으로 만든 뒤 회전해서 쓴다)
// 출력 방향에서 +y 쪽이 위가 되도록 45° 지붕을 붙인다. 지름 d, 길이 t (가운데 정렬)
module teardrop_hole(d, t = 50) {
    translate([0, 0, -t / 2]) linear_extrude(t) union() {
        circle(d = d);
        polygon([[-d / 2 * cos(45), d / 2 * sin(45)], [0, d / 2 / cos(45)], [d / 2 * cos(45), d / 2 * sin(45)]]);
    }
}
