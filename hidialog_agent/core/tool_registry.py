class ToolRegistry:
    def __init__(self):
        self.tools = dict()

    def register_tool(self, name, func, description=''):
        self.tools[name] = {'func': func, 'description': description}

    def call_tool(self, name, *args, **kwargs):
        if name in self.tools:
            return self.tools[name]['func'](*args, **kwargs)
        else:
            return f'Tool {name} 未注册'

    def available_tools_description(self) -> str:
        if not self.tools:
            return '无可用工具。'
        lines = []
        for name, meta in self.tools.items():
            description = meta.get('description') or '无描述'
            lines.append(f"- {name}(input): {description}")
        return '\n'.join(lines)
