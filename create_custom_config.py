import json
import sys

def update_config(num_runners, num_chasers, base_config="experiments/configs/config_complex.json", out_config="experiments/configs/config_custom.json"):
    with open(base_config, "r") as f:
        config = json.load(f)

    # Base stats for runners and chasers
    runner_template = {"start": [9, 0], "stamina": 5, "climb": 2, "max_stamina": 5, "jump_length": 2, "safe_drop": 3}
    chaser_template = {"start": [0, 0], "stamina": 5, "climb": 2, "max_stamina": 5, "jump_length": 2, "safe_drop": 3}

    # Alternate starting positions so they don't overlap exactly if possible
    # (Just a simple offset for demo purposes)
    config["runners"] = []
    for i in range(num_runners):
        r = runner_template.copy()
        r["start"] = [9, min(i, 9)]
        config["runners"].append(r)

    config["chasers"] = []
    for i in range(num_chasers):
        c = chaser_template.copy()
        c["start"] = [0, min(i, 9)]
        config["chasers"].append(c)

    with open(out_config, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Created {out_config} with {num_runners} runners and {num_chasers} chasers.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python create_custom_config.py <num_runners> <num_chasers>")
    else:
        update_config(int(sys.argv[1]), int(sys.argv[2]))
