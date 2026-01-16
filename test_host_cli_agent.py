import time
import re
from desktop_env.controllers.python import PythonController

# 替换为你虚拟机的真实 IP
VM_IP = "192.168.74.129"
PORT = 5000

# 我们在 Server 端定义的结束标记
MAGIC_PROMPT = "<OSWORLD_CMD_DONE>"


def run_cli_session():
    # 1. 初始化 Controller
    print(f"Connecting to {VM_IP}:{PORT}...")
    controller = PythonController(vm_ip=VM_IP, server_port=PORT)

    # 2. 初始化 Terminal
    print("Initializing Terminal Session...")
    if not controller.init_persistent_terminal():
        print("Failed to init terminal. Make sure VM server is running main_cli.py")
        return

    # 模拟 Agent 的交互循环
    while True:
        # --- 模拟 Agent 思考 ---
        command = input("\nUSER@HOST (You) > ")
        if command.lower() in ['exit', 'quit']:
            break

        # --- 模拟 DesktopEnv.step 开始 ---

        # Step A: 发送命令
        print("Agent sending command...")
        if not controller.send_terminal_command(command):
            print("Failed to send command.")
            continue

        # Step B: 轮询获取输出 (Polling Loop)
        # 这是 Env 处理 CLI 最关键的部分：我们需要一直读，直到看到结束标记
        full_observation = ""
        start_time = time.time()
        timeout = 30  # 30秒超时
        cmd_finished = False

        print("Waiting for output stream...")

        while time.time() - start_time < timeout:
            # 获取增量片段
            chunk = controller.get_pty_output()

            if chunk:
                # 实时打印出来给我们看 (调试用)
                print(chunk, end="", flush=True)
                full_observation += chunk

            # 检查结束标记
            if MAGIC_PROMPT in full_observation:
                cmd_finished = True
                break

            time.sleep(0.1)  # 避免请求太频繁

        # Step C: 清洗 Observation (可选)
        # 去掉那个魔法标记，换成标准的 Prompt 给模型看，或者直接保留
        final_obs = full_observation.replace(MAGIC_PROMPT, "\nuser@osworld:~$ ")

        # --- 模拟 DesktopEnv.step 结束 ---

        if not cmd_finished:
            print("\n[TIMEOUT] Command took too long or no prompt detected.")

        print("\n\n--- Agent Observation Received ---")
        # print(repr(final_obs)) # 打印原始字符供检查


if __name__ == "__main__":
    run_cli_session()