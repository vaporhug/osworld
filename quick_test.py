import os
import time
from desktop_env.desktop_env import DesktopEnv
from mm_agents.agent import PromptAgent
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# ================= 1. 定义一个“中等难度”的 CLI 任务 =================
# 任务：在 Documents 目录下创建一个名为 system_check.sh 的脚本，
# 内容是打印 "System OK"，使其可执行，并运行它。
task = {
    "id": "cli-script-task",
    "instruction": """
    Please perform the following operations in the terminal:
    1. Navigate to the 'Documents' directory.
    2. Create a shell script named 'system_check.sh'.
    3. The script should output the text "System OK".
    4. Make the script executable.
    5. Run the script to verify the output.
    """,
    "config": [],
    "evaluator": {
        # 评测标准：检查文件是否存在，是否可执行，内容是否正确
        "func": "check_include_exclude",
        "result": {
            "type": "vm_command_line",
            # 这是一个复合检查命令：
            # 1. test -x 检查是否可执行
            # 2. grep 检查内容
            # 3. 运行脚本看输出
            "command": "bash -lc 'cd ~/Documents && test -x system_check.sh && ./system_check.sh'"
        },
        "expected": {
            "type": "rule",
            "rules": {
                "include": ["System OK"],  # 期望输出中包含 System OK
                "exclude": ["Permission denied", "No such file"]
            }
        },
    }
}

# ================= 2. 初始化环境 (CLI 模式) =================
print("[Init] Initializing DesktopEnv in CLI Mode...")
env = DesktopEnv(
    provider_name="vmware",  # 或者 "docker"
    action_space="cli",  # <--- 【关键】指定新的 Action Space
    require_a11y_tree=False,  # CLI 模式不需要 A11y 树
    require_terminal=True,  # 需要终端输出
    snapshot_name="v1"  # 你的快照名称
)

# ================= 3. 初始化 Agent (CLI 模式) =================
print("[Init] Initializing PromptAgent...")
agent = PromptAgent(
    model="gpt-4o",
    max_tokens=1024,
    top_p=0.9,
    temperature=0.1,  # CLI 操作建议降低温度，这就精确性要求高
    action_space="cli",  # <--- 【关键】必须和 Env 一致
    observation_type="cli_text",  # <--- 【关键】指定只看纯文本
    max_trajectory_length=10  # 记忆长度
)

# ================= 4. 重置与启动 =================
print("[Reset] Resetting Environment and Agent...")
# 这会触发 env.reset -> controller.init_persistent_terminal
obs = env.reset(task_config=task)
agent.reset()

print("=" * 50)
print("CLI Agent 测试开始")
print(f"初始终端输出:\n{obs.get('terminal', '')}")
print("=" * 50)

max_steps = 15
step_idx = 0
done = False

# ================= 5. 核心循环 =================
while not done and step_idx < max_steps:
    print(f"\n>>> Step {step_idx + 1}")

    # A. 思考 (Predict)
    # Agent 会看到 obs['terminal'] 中的文本历史
    response, actions = agent.predict(task['instruction'], obs)

    print(f"[Agent Thought]:\n{response}")

    # B. 行动 (Act)
    # actions 应该是一个包含 Bash 命令字符串的列表，例如 ['cd Documents']
    for action in actions:
        if not action or action.strip() == "": continue

        # 这里的 action 是纯文本命令字符串
        print(f"[Agent Command]: {action}")

        # 执行动作 -> 发送命令 -> 轮询等待 -> 获取完整输出
        obs, reward, done, info = env.step(action)

        # 打印当前这一步产生的终端输出（给人类观察）
        current_output = obs.get('terminal', '')
        print(f"--- Terminal Output ---\n{current_output}\n-----------------------")

        if done:
            print("[System] Agent signaled DONE.")
            break

    step_idx += 1
    # CLI 模式其实不需要额外的 sleep，因为 env.step 内部已经有了轮询等待
    # 但为了观察日志不至于刷太快，可以留着
    time.sleep(1)

# ================= 6. 评分 =================
print("\n[Evaluation] Evaluating task...")
score = env.evaluate()
print(f"最终得分: {score}")

env.close()