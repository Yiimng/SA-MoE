import os
import random
import os, time


if __name__ == '__main__':

    temp_dir = 'hdtts-main-' + (time.strftime("%Y%m%d_%H%M%S") + '/')

    os.system('rsync -a --exclude=\'logs/\' --exclude=\'docs/\' hdtts-main/ ' + temp_dir)
    os.system(f'cd {temp_dir} ; mkdir logs')

    script_name = "run_realworld.py"
    model = input("use samoe (leave empty) or others:")
    if model == '':
        model = 'samoe'
    elif model == 'g':
        model = 'samoe_g'
    elif model == 'a':
        model = 'samoe_a'

    seed = input("use 2026 (leave empty) or others:")
    if seed == '':
        seed = '2026'

    mode = input("use block_t (leave empty) or others:")
    if mode == '' or mode == 't':
        mode = 'block_t'
    elif mode == 'st':
        mode = 'block_st'
    elif mode == 'p':
        mode = 'point'
    elif mode == 'all':
        mode = ['point', "block_t", "block_st"]
    elif mode == 'all-p':
        mode = ["block_t", "block_st"]
    elif mode == 'all-t':
        mode = ['point', "block_st"]
    elif mode == 'all-st':
        mode = ['point',"block_t"]


    data = input("please input the dataset: ")
    device = input("please input the device id (0 or 1): ")
    user_args = input("please input the user args (ni nd ns uas...): ")

    explain = input("please input the explain (leave empty if not need): ")
    times = input("please input the times (leave empty if 3):")


    remove = input("weather keep the temp dir (y for yes, empty for no):")
    if remove == 'y' or remove == 'yes':
        keep_temp = True
    else:
        keep_temp = False

    if times == '':
        times = 3
    if seed == 'r':
        seed = [random.randint(i, 100000) for i in range(int(times))]

    if isinstance(mode, list):
        for m in mode:
            if not isinstance(seed, list):
                cmd_ = "python " + script_name + " " + f"model={model} " + f"dataset/mode={m} " + f"dataset={data} " + f"+seed={seed} " + f"+dv={device} " + user_args
            else:
                cmd_ = None


            for i in range(int(times)):
                print()
                print(f"run wangyiming {m} cmd--", i)
                if cmd_ is None:
                    cmd_ = "python " + script_name + " " + f"model={model} " + f"dataset/mode={m} " + f"dataset={data} " + f"+seed={seed[i]} " + f"+dv={device} " + user_args
                    cmd = f'cd {temp_dir} ; ' + cmd_
                    cmd_ = None
                else:
                    cmd = f'cd {temp_dir} ; ' + cmd_
                os.system(cmd)

            for i in range(int(times)):
                print(cmd)

        if not keep_temp:
            os.system(f'rm -r {temp_dir}')
        else:
            print(temp_dir)
    else:
        if not isinstance(seed, list):
            cmd_ = "python " + script_name + " " + f"model={model} " + f"dataset/mode={mode} " + f"dataset={data} " + f"+seed={seed} " + f"+dv={device} " + user_args
        else:
            cmd_ = None

        for i in range(int(times)):
            print("run wangyiming cmd--", i)
            if cmd_ is None:
                cmd_ = "python " + script_name + " " + f"model={model} " + f"dataset/mode={mode} " + f"dataset={data} " + f"+seed={seed[i]} " + f"+dv={device} " + user_args
                cmd = f'cd {temp_dir} ; ' + cmd_
                cmd_ = None
            else:
                cmd = f'cd {temp_dir} ; ' + cmd_
            os.system(cmd)

        if not keep_temp:
            os.system(f'rm -r {temp_dir}')
        else:
            print(temp_dir)

        for i in range(int(times)):
            print("python " + script_name + " " + f"model={model} " + f"dataset/mode={mode} " + f"dataset={data} " + f"+seed={seed[i]} " + f"+dv={device} " + user_args )
        print(explain)
