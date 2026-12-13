// 장비 외형 더미 (간섭 확인용, 출력하지 않음)
include <../params.scad>

// Orin 개발 키트: 바닥 z=0, 가운데 정렬
module dummy_orin() {
    color("darkgreen", 0.6) translate([-orin_l / 2, -orin_w / 2, 0]) cube([orin_l, orin_w, orin_h]);
    // 팬 위로 비울 공간
    color("red", 0.15) translate([-orin_l / 2, -orin_w / 2, orin_h]) cube([orin_l, orin_w, orin_fan_clear]);
}

// D435: 뒷면이 y=0, 바닥 z=0, 가로 중심 x=0, 렌즈는 -y 쪽(앞)
module dummy_d435() {
    color("dimgray", 0.8)
        translate([-d435_l / 2, -d435_d, 0])
            hull() {
                r = d435_h / 2;
                translate([r, 0, r]) rotate([-90, 0, 0]) cylinder(r = r, h = d435_d);
                translate([d435_l - r, 0, r]) rotate([-90, 0, 0]) cylinder(r = r, h = d435_d);
            }
    // 왼쪽 끝 USB 커넥터 + 케이블 공간
    color("orange", 0.3)
        translate([-d435_l / 2 - d435_usb_clear, -d435_d / 2 - d435_usb_conn_w / 2, d435_h / 2 - d435_usb_conn_h / 2])
            cube([d435_usb_clear, d435_usb_conn_w, d435_usb_conn_h]);
}

// STS3215 몸체 (혼·귀 제외): 바닥 z=0, 가운데 정렬 (조립 모델 상자용)
module dummy_sts3215() {
    color("black", 0.7) translate([-sts_l / 2, -sts_w / 2, 0]) cube([sts_l, sts_w, sts_h]);
}

// STS3215 실제 형상에 가깝게 (STEP 기준). 원점 = 몸체 가운데, 출력축은 +x 쪽, 출력면 +z
// idler = true면 아랫면 보조 혼까지 그린다
module dummy_sts3215_full(idler = true) {
    color("black", 0.85) translate([-sts_l / 2, -sts_w / 2, -sts_t / 2]) cube([sts_l, sts_w, sts_t]);
    // 축 테두리
    color("black") for (s = [-1, 1]) translate([sts_shaft_x, 0, s > 0 ? sts_t / 2 : -sts_t / 2 - 1.5])
        cylinder(d = sts_collar_d, h = 1.5);
    // 출력 혼
    color("silver") translate([sts_shaft_x, 0, sts_horn_z0]) cylinder(d = sts_horn_d, h = sts_horn_z1 - sts_horn_z0);
    // 보조 축 + 보조 혼
    color("silver") translate([sts_shaft_x, 0, -sts_t / 2 - sts_idler_boss_h]) cylinder(d = sts_idler_boss_d, h = sts_idler_boss_h);
    if (idler) color("silver") translate([sts_shaft_x, 0, -sts_horn_z1]) cylinder(d = sts_horn_d, h = sts_horn_z1 - sts_horn_z0);
    // 커넥터
    color("white") translate([sts_conn_x - sts_conn_w / 2, -sts_conn_y, -sts_t / 2 - sts_conn_h]) cube([sts_conn_w, 2 * sts_conn_y, sts_conn_h]);
}

// 터틀봇3 와플 파이 (조립 좌표: 원점 = 바퀴 축 가운데 바닥, x 앞)
module dummy_waffle_pi() {
    // 차체
    color("dimgray", 0.5)
        translate([tb_body_cx - tb_body_l / 2, -tb_body_w / 2, tb_body_z0])
            cube([tb_body_l, tb_body_w, tb_top_z - tb_body_z0]);
    // 바퀴
    for (s = [-1, 1]) color("black", 0.8)
        translate([0, s * tb_wheel_y, tb_wheel_r]) rotate([90, 0, 0])
            cylinder(r = tb_wheel_r, h = tb_wheel_w, center = true);
    // 뒤 캐스터
    for (s = [-1, 1]) color("silver")
        translate([tb_caster_x, s * tb_caster_y, 8]) sphere(r = 8);
    // 라이다
    color("orange", 0.8)
        translate([tb_lidar_x, 0, tb_top_z]) cylinder(d = tb_lidar_d, h = tb_lidar_top - tb_top_z);
}

// STS3215 출력축 표시 (원점 = 축, +z 방향으로 혼)
module dummy_horn() {
    color("white") cylinder(d = 20, h = 3);
}
