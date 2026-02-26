import os


# if __name__ == '__main__':
#     script_name = "run_realworld.py"
#     model = input("use samoe (leave empty) or others:")
#     if model == '':
#         model = 'samoe'
#     mode = input("use block_t (leave empty) or others:")
#     if mode == '':
#         mode = 'block_t'
#     data = input("please input the dataset: ")
#     device = input("please input the device id (0 or 1): ")
#     user_args = input("please input the user args (ni nd ns uas...): ")
#
#     explain = input("please input the explain (leave empty if not need): ")
#
#     cmd = "python " + script_name + " " + f"model={model} " + f"dataset/mode={mode} " + f"dataset={data} " + f"+dv={device} " + user_args
#
#     times = input("please input the times (leave empty if 3):")
#     if times == '':
#         times = 3
#
#     for i in range(int(times)):
#         print("run wangyiming cmd--", i)
#         os.system(cmd)
#
#     print(cmd)
#     print(cmd)
#     print(cmd)
#     print(explain)
#

# model=samoe dataset=nyc dataset/mode=block_t +seed=2026 +ns=1 +nd=1 +dv=1



if __name__ == '__main__':
    a = input("a=")
    b = input("b=")
    c = input("c=")


    for i in range(1000):
        print(a, b, c)