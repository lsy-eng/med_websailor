class MemoryManager:
    def __init__(self):
        self.memory = []

    def add_to_memory(self, text):
        self.memory.append(text)

    def get_compressed_memory(self):
        # 简单压缩: 只保留最后5条记录
        return '\n'.join(self.memory[-5:])
