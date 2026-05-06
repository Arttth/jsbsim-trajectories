import jsbsim
import json
import math
import random
import csv
import os
import uuid
from typing import List, Dict

def generate_ic_json(aircraft_name="A4", output_file="ic.json"):
    fdm = jsbsim.FGFDMExec(None)
    fdm.load_model(aircraft_name)
    
    fdm['propulsion/set-running'] = -1
    
    # Пределы угла атаки для триммирования
    fdm['aero/alpha-max-rad'] = math.radians(12)
    fdm['aero/alpha-min-rad'] = math.radians(-4.0)
    
    # Ваши начальные условия (можно менять)
    fdm['ic/h-sl-ft'] = 2000          # высота над уровнем моря (футы)
    fdm['ic/vc-kts'] = 300            # приборная скорость (узлы)
    fdm['ic/gamma-deg'] = 5           # угол наклона траектории (градусы)
    
    # Инициализация модели
    fdm.run_ic()
    
    # Сбор всех свойств ic/
    ic_data = {}
    for prop in fdm.get_property_catalog():
        if prop.startswith('ic/'):
            # Имя свойства без лишних пробелов
            prop_name = prop.split()[0]
            ic_data[prop_name] = fdm.get_property_value(prop_name)
    
    # Сохранение в JSON
    with open(output_file, 'w') as f:
        json.dump(ic_data, f, indent=2)
    
    print(f"Сохранено {len(ic_data)} параметров в {output_file}")
    return ic_data

def load_ic_from_json(fdm: jsbsim.FGFDMExec, json_path: str) -> None:
    """
    Загружает начальные условия из JSON-файла и устанавливает их в JSBSim.
    
    Args:
        fdm: Экземпляр JSBSim FGFDMExec
        json_path: Путь к файлу ic.json
    """
    with open(json_path, 'r') as f:
        ic_data = json.load(f)
    
    for prop_name, value in ic_data.items():
        try:
            fdm[prop_name] = value
        except Exception as e:
            print(f"Ошибка при установке {prop_name}={value}: {e}")
            
            

def create_trajectory_id() -> str:
    return str(uuid.uuid4())


def ensure_csv_header(csv_path: str, fieldnames: List[str]):
    file_exists = os.path.exists(csv_path)
    need_header = True

    if file_exists and os.path.getsize(csv_path) > 0:
        need_header = False

    if need_header:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def append_rows_to_csv(csv_path: str, fieldnames: List[str], rows: List[Dict]):
    ensure_csv_header(csv_path, fieldnames)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerows(rows)


def collect_state_row(
    fdm,
    trajectory_id: str,
    aircraft_name: str,
    trajectory_type: str,
) -> Dict:
    row = {
        "time": fdm.get_sim_time(),
        "trajectory_id": trajectory_id,
        "aircraft_name": aircraft_name,
        "trajectory_type": trajectory_type,

        "lat_deg": fdm["position/lat-gc-deg"],
        "lon_deg": fdm["position/long-gc-deg"],
        "alt_ft": fdm["position/h-sl-ft"],

        "phi_deg": fdm["attitude/phi-deg"],
        "theta_deg": fdm["attitude/theta-deg"],
        "psi_deg": fdm["attitude/psi-deg"],
        "gamma_deg": fdm["flight-path/gamma-deg"],

        "vc_kts": fdm["velocities/vc-kts"],
        "vt_kts": fdm["velocities/vtrue-kts"],

        "vn_fps": fdm["velocities/v-north-fps"],
        "ve_fps": fdm["velocities/v-east-fps"],
        "vd_fps": fdm["velocities/v-down-fps"],
    }
    return row


CSV_FIELDS = [
    "time",
    "trajectory_id",
    "aircraft_name",
    "trajectory_type",

    "lat_deg",
    "lon_deg",
    "alt_ft",

    "phi_deg",
    "theta_deg",
    "psi_deg",
    "gamma_deg",

    "vc_kts",
    "vt_kts",

    "vn_fps",
    "ve_fps",
    "vd_fps",
]


def generate_random_coordinates(lat_center, lon_center, radius_km, num_points=1):
    """
    Генерирует случайные координаты в круге заданного радиуса (км) вокруг центра.

    Аргументы:
        lat_center, lon_center: координаты центра в градусах
        radius_km: радиус круга в километрах
        num_points: количество генерируемых точек

    Возвращает:
        Список кортежей (широта, долгота) в градусах
    """
    R_earth = 6371.0  # средний радиус Земли (км)
    
    # Перевод центра в радианы
    lat0 = math.radians(lat_center)
    lon0 = math.radians(lon_center)
    
    results = []
    for _ in range(num_points):
        # 1. Случайное направление (азимут)
        theta = random.uniform(0, 2 * math.pi)
        
        # 2. Случайное расстояние с распределением, пропорциональным площади круга
        #    (плотность вероятности: 2 * r / R^2)
        r = radius_km * math.sqrt(random.uniform(0, 1))
        
        # 3. Угловое расстояние (в радианах)
        delta = r / R_earth
        
        # 4. Вычисление новой широты и долготы (сферическая навигация)
        lat = math.asin(
            math.sin(lat0) * math.cos(delta) +
            math.cos(lat0) * math.sin(delta) * math.cos(theta)
        )
        lon = lon0 + math.atan2(
            math.sin(theta) * math.sin(delta) * math.cos(lat0),
            math.cos(delta) - math.sin(lat0) * math.sin(lat)
        )
        
        # Перевод обратно в градусы
        results.append((math.degrees(lat), math.degrees(lon)))
    
    return results if num_points > 1 else results[0]

    