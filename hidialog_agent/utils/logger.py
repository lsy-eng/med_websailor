import os
LOG_PATH = './logs/hidialog.log'
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

class Logger:
    def __init__(self, name="ReActAgent"):
        self.name = name
        self.log_path = LOG_PATH

    def log_thought(self, text):
        print('\n🤔 思考链:', text)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(text + '\n---\n')

    def info(self, msg):
        print(f"[INFO][{self.name}] {msg}")
