import os
import time
from desktop_env.desktop_env import DesktopEnv
from mm_agents.agent import PromptAgent  # <--- 1. 引入 Agent
from dotenv import load_dotenv  # <--- 新增

# 加载 .env 文件（默认读取当前目录下的 .env）
load_dotenv()
# 确保你有 API Key，如果没有在系统设置，可以在这里临时设置
# os.environ["OPENAI_API_KEY"] = "sk-..."
print(os.environ["OPENAI_API_BASE"])
print(os.environ["OPENAI_API_KEY"])
# 定义任务
task = {
    "id": "demo-create-file-agent",
    "instruction": "Create a new text file named 'hello_ai.txt' on the Desktop.",  # 指令改得自然一点
    "config": [],  # 这里留空，让 Agent 自己去处理
    "evaluator": {
        "func": "check_include_exclude",
        "result": {
            "type": "vm_command_line",
            "command": "bash -lc 'test -f ~/Desktop/hello_ai.txt && echo OK || echo FAIL'"
        },
        "expected": {"type": "rule", "rules": {"include": ["OK"], "exclude": ["FAIL"]}},
    }
}

# 2. 初始化环境
# observation_type="screenshot_a11y_tree" 是目前最强的模式（视觉+DOM树）
env = DesktopEnv(
    provider_name="vmware",
    action_space="pyautogui",
    require_a11y_tree=True,
    snapshot_name="v1"
)

# 3. 初始化 Agent (大脑)
agent = PromptAgent(
    model="gpt-4o",  # 指定模型
    max_tokens=1500,  # 思考的最大长度
    top_p=0.9,
    temperature=1.0,
    action_space="pyautogui",  # 必须和 env 一致
    observation_type="screenshot_a11y_tree",  # 必须和 env 一致
    max_trajectory_length=3  # 上下文记忆长度，显存够大可以设大点
)

print("正在重置环境...")
obs = env.reset(task_config=task)
agent.reset()  # Agent 也需要重置（清空短期记忆）

print("Agent 开始接管操作...")
max_steps = 10  # 给它 10 步的机会
step_idx = 0
done = False

# 4. 核心循环 (The Loop)
while not done and step_idx < max_steps:
    print(f"\n--- Step {step_idx + 1} ---")

    # A. 思考 (Predict)
    # 传入指令和当前的观察(截图+树)，返回回复和动作列表
    response, actions = agent.predict(task['instruction'], obs)

    print(f"Agent 想法: {response}")
    print(f"Agent 动作: {actions}")

    # B. 行动 (Act)
    for action in actions:
        if action.strip() == "": continue

        # 执行动作
        obs, reward, done, info = env.step(action)

        # 如果 Agent 觉得做完了（有些 Agent 会输出 DONE），或者任务强制结束
        if done:
            break

    step_idx += 1
    time.sleep(2)  # 稍微等一下让界面刷新

# 5. 评分
print("\n正在评分...")
score = env.evaluate()
print(f"最终得分: {score}")

env.close()