"""Tests unitaires du seul bloc VEHICLE : `python -m pytest -q`."""

from math import isfinite, pi

import pytest
from ezdolly.vehicle import EZDollyVehicle, VehicleParams


def params_without_resistances(**kwargs):
    return VehicleParams(
        rolling_resistance_coefficient=0.0,
        startup_resistance_coefficient=0.0,
        **kwargs,
    )


def test_easy_mile_dimensions_are_correct():
    p = VehicleParams()
    assert p.mass_kg == 4900.0
    assert p.wheelbase_m == 4.8 and p.track_m == 2.2
    assert p.wheel_radius_m == 0.24 and p.gear_ratio == 26.0


def test_four_angles_and_four_torques_return_three_values():
    result = EZDollyVehicle().step([0] * 4, [0] * 4, 0.01)
    assert isinstance(result, tuple) and len(result) == 3


def test_rest_without_commands_remains_stationary():
    car = EZDollyVehicle()
    for _ in range(20):
        assert car.step([0] * 4, [0] * 4, 0.01) == (0.0, 0.0, 0.0)


def test_steering_only_at_rest_does_not_create_motion():
    car = EZDollyVehicle()
    assert car.step([0.1, 0.08, -0.1, -0.08], [0] * 4, 0.1) == (0.0, 0.0, 0.0)


def test_startup_below_threshold_vehicle_remains_stopped():
    car = EZDollyVehicle()
    assert car.step([0] * 4, [1.0] * 4, 0.1) == (0.0, 0.0, 0.0)


def test_startup_above_threshold_vehicle_moves():
    car = EZDollyVehicle()
    v, vy, r = car.step([0] * 4, [4.0] * 4, 0.1)
    assert v > 0 and r == pytest.approx(0.0)


def test_startup_threshold_is_not_double_counted():
    # Avec 4 Nm/moteur > seuil de démarrage, on applique seulement F_rr.
    car = EZDollyVehicle()
    v, _, _ = car.step([0] * 4, [4.0] * 4, 0.1)
    driving_force = 4 * (26 * 4.0 / 0.24)
    f_rr = 0.01 * 4900 * 9.81
    assert v == pytest.approx(0.1 * (driving_force - f_rr) / 4900)


def test_straight_motion_matches_newton_without_resistances():
    car = EZDollyVehicle(params_without_resistances())
    v, vy, r = car.step([0] * 4, [5] * 4, 0.1)
    expected = 0.1 * (4 * 26 * 5 / 0.24) / 4900
    assert v == pytest.approx(expected)
    assert r == pytest.approx(0.0)


def test_loaded_vehicle_accelerates_less():
    empty = EZDollyVehicle(params_without_resistances(mass_kg=4900))
    loaded = EZDollyVehicle(params_without_resistances(mass_kg=11900))
    v_empty, _, _ = empty.step([0] * 4, [10] * 4, 0.1)
    v_loaded, _, _ = loaded.step([0] * 4, [10] * 4, 0.1)
    assert 0 < v_loaded < v_empty


def test_rolling_resistance_decelerates_with_zero_torque():
    car = EZDollyVehicle(initial_v_m_s=2.0)
    v, vy, r = car.step([0] * 4, [0] * 4, 0.2)
    assert v < 2.0 and v > 0
    assert r == pytest.approx(0.0)


def test_no_rolling_resistance_means_constant_speed():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    v, vy, r = car.step([0] * 4, [0] * 4, 0.2)
    assert v == pytest.approx(2.0)
    assert r == pytest.approx(0.0)


def test_front_rear_opposite_steering_produces_positive_yaw():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    _, vy, r = car.step([0.10, 0.08, -0.10, -0.08], [0] * 4, 0.01)
    assert r > 0


def test_reverse_steering_produces_negative_yaw():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    _, vy, r = car.step([-0.10, -0.08, 0.10, 0.08], [0] * 4, 0.01)
    assert r < 0


def test_differential_torque_produces_positive_yaw():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    _, vy, r = car.step([0] * 4, [5, 10, 5, 10], 0.01)
    assert r > 0


def test_reversed_differential_torque_produces_negative_yaw():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    _, vy, r = car.step([0] * 4, [10, 5, 10, 5], 0.01)
    assert r < 0


def test_steering_angles_pass_through_without_recalculating_ackermann():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    v, vy, r = car.step([0.21, 0.07, -0.12, -0.05], [5, 8, 7, 9], 0.01)
    assert v > 0 and isfinite(r)


def test_lateral_velocity_is_returned_and_matches_internal_state():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    result = car.step([0.10, 0.08, -0.10, -0.08], [5] * 4, 0.1)
    assert len(result) == 3
    assert result[1] == pytest.approx(car.vy_m_s)
    assert isfinite(result[1])


def test_yaw_rate_reduces_after_releasing_steering():
    car = EZDollyVehicle(params_without_resistances(), initial_v_m_s=2.0)
    for _ in range(50):
        car.step([0.08, 0.07, -0.08, -0.07], [0] * 4, 0.01)
    yaw_before = abs(car.psi_dot_m)
    for _ in range(50):
        car.step([0] * 4, [0] * 4, 0.01)
    assert abs(car.psi_dot_m) < yaw_before


def test_no_backward_motion_at_rest():
    car = EZDollyVehicle(params_without_resistances())
    assert car.step([0] * 4, [-5] * 4, 0.01)[0] == 0


def test_low_speed_computation_remains_finite():
    car = EZDollyVehicle(initial_v_m_s=1e-8)
    for _ in range(100):
        v, vy, r = car.step([0.10, 0.08, -0.10, -0.08], [4] * 4, 0.01)
    assert isfinite(v) and isfinite(vy) and isfinite(r) and vy == pytest.approx(car.vy_m_s)


def test_adhesion_caps_wheel_forces():
    car = EZDollyVehicle(VehicleParams(tire_road_mu=0.1))
    fx, fy, _ = car._forces_and_moment((0, 0, 0, 0), (100, 100, 100, 100))
    assert fx == pytest.approx(0.1 * 4900 * 9.81)
    assert fy == pytest.approx(0.0)


def test_invalid_wheel_count_raises():
    car = EZDollyVehicle()
    with pytest.raises(ValueError):
        car.step([0] * 3, [0] * 4, 0.01)
    with pytest.raises(ValueError):
        car.step([0] * 4, [0] * 5, 0.01)


def test_angles_in_degrees_instead_of_radians_raise():
    with pytest.raises(ValueError):
        EZDollyVehicle().step([15] * 4, [0] * 4, 0.01)


def test_invalid_time_step_raises():
    with pytest.raises(ValueError):
        EZDollyVehicle().step([0] * 4, [0] * 4, -0.01)


def test_startup_coefficient_below_rolling_coefficient_is_invalid():
    with pytest.raises(ValueError):
        VehicleParams(startup_resistance_coefficient=0.005)


def test_initial_yaw_inertia_and_validated_parameter_overrides():
    p = VehicleParams(yaw_inertia_kg_m2=25_000.0)
    assert p.iz_kg_m2 == 25_000.0
    assert p.positions_m == ((2.4, 1.1), (2.4, -1.1), (-2.4, 1.1), (-2.4, -1.1))
