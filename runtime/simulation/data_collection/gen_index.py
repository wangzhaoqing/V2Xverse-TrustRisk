import os
from tqdm import tqdm

data_index = ""
frame_all = 0
sample_all = 0
route_num = {}
town_num = {}

dataset_directory = 'dataset'

for i in range(1):
    data_dir = os.path.join(dataset_directory, "weather-%d/data" % i)

    if not os.path.isdir(data_dir):
        print("[skip missing data dir]", data_dir)
        continue

    subs = os.listdir(data_dir)

    for sub in tqdm(subs):
        # 只处理 routes_* 目录，跳过 .ipynb_checkpoints、zip、其他异常项
        if not sub.startswith("routes_") or len(sub.split("_")) < 3:
            print("[skip invalid entry]", sub)
            continue

        seq_len = 1000000
        sub_path = os.path.join(dataset_directory, "weather-{}/data/{}/".format(i, sub))

        if not os.path.isdir(sub_path):
            print("[skip non-dir]", sub_path)
            continue

        try:
            agent_list = os.listdir(sub_path)
        except Exception as e:
            print("[skip unreadable]", sub_path, e)
            continue

        ego_candidates = [ego for ego in agent_list if ego.startswith('ego')]
        rsu_list = [rsu for rsu in agent_list if rsu.startswith('rsu')]

        # 只保留有 rgb_front 的 ego_vehicle
        ego_list = []
        for ego in ego_candidates:
            ego_path = os.path.join(sub_path, ego)
            rgb_front_path = os.path.join(ego_path, 'rgb_front')

            if not os.path.isdir(rgb_front_path):
                print("[skip missing rgb_front]", rgb_front_path)
                continue

            seq_len_ego = len(os.listdir(rgb_front_path))
            if seq_len > seq_len_ego:
                seq_len = seq_len_ego

            ego_list.append(ego)

        # 如果没有有效 ego，跳过该 route
        if len(ego_list) == 0:
            print("[skip no valid ego]", sub_path)
            continue

        if seq_len > 50:
            if len(ego_list) == 1 and len(rsu_list) == 0:
                continue

            town_route_id = sub.split('_')[1] + '_' + sub.split('_')[2]

            if town_route_id not in route_num:
                town = int(sub.split('_')[1][-2:])

                route_num[town_route_id] = {
                    'seq_len': seq_len,
                    'sub_path': sub_path,
                    'len(ego_list)': len(ego_list)
                }

                if town not in town_num:
                    town_num[town] = 1
                else:
                    town_num[town] += 1

            elif route_num[town_route_id]['seq_len'] < seq_len:
                route_num[town_route_id] = {
                    'seq_len': seq_len,
                    'sub_path': sub_path,
                    'len(ego_list)': len(ego_list)
                }


exist_path = []
print(len(exist_path))

with open(os.path.join(dataset_directory, "dataset_index.txt"), 'w') as f:
    for town_route_id in route_num:
        if route_num[town_route_id]['sub_path'] in exist_path:
            continue

        route_num[town_route_id]['seq_len'] -= 25

        data_index += "{} {} {}\n".format(
            route_num[town_route_id]['sub_path'],
            route_num[town_route_id]['seq_len'],
            route_num[town_route_id]['len(ego_list)']
        )

        seq_len = route_num[town_route_id]['seq_len']
        frame_all += seq_len
        sample_all += seq_len * route_num[town_route_id]['len(ego_list)']

    f.write(data_index)

print('frames:', frame_all)
print('samples:', sample_all)
print(town_num)
