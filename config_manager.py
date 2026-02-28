import json
import os
import sys
import tempfile

# 默认规则示例
DEFAULT_RULES = [
    {"keyword": "鸡", "audio": "sounds/你干嘛.mp3"},
    {"keyword": "龙", "audio": "sounds/龙，可是帝王之征啊.mp3"},
    {"keyword": "恭喜", "audio": "sounds/恭喜爹可以称帝了.mp3"},
]


def get_app_dir():
    """获取程序所在的目录 (config.json将生成在这里)"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


class ConfigManager:
    def __init__(self):
        # 优先使用程序目录，若不可写则回退到用户目录/临时目录，避免写配置时崩溃
        self.data_dir = self.resolve_data_dir()

        self.config_file = os.path.join(self.data_dir, "config.json")
        self.rules_file = os.path.join(self.data_dir, "rules.json")
        self.settings = self.load_settings()
        self.rules = self.load_rules()

    def is_dir_writable(self, path):
        try:
            os.makedirs(path, exist_ok=True)
        except Exception:
            return False

        test_file = os.path.join(path, ".write_test.tmp")
        try:
            with open(test_file, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(test_file)
            return True
        except Exception:
            try:
                if os.path.exists(test_file):
                    os.remove(test_file)
            except Exception:
                pass
            return False

    def resolve_data_dir(self):
        candidates = [
            os.path.join(get_app_dir(), "AutoMeme_Config"),
        ]

        local_appdata = os.getenv("LOCALAPPDATA")
        if local_appdata:
            candidates.append(os.path.join(local_appdata, "AutoMemeDetector", "AutoMeme_Config"))

        roaming_appdata = os.getenv("APPDATA")
        if roaming_appdata:
            candidates.append(os.path.join(roaming_appdata, "AutoMemeDetector", "AutoMeme_Config"))

        candidates.append(os.path.join(tempfile.gettempdir(), "AutoMemeDetector", "AutoMeme_Config"))

        for path in candidates:
            if self.is_dir_writable(path):
                return path

        # 极端情况下回退程序目录，后续保存函数有异常保护，不会导致崩溃
        return os.path.join(get_app_dir(), "AutoMeme_Config")

    def load_settings(self):
        default = {
            "volume": 70,
            "input_device": None,
            "output_device": None,  # 扬声器设备
            "hotkey": "alt+m",
            "stop_hotkey": "alt+p",  # 停止播放快捷键
            "screen_ocr_enabled": False,  # 默认关闭，节省资源
            "microphone_detection_enabled": True,  # 麦克风检测，默认开启
            "speaker_detection_enabled": False,  # 扬声器检测，默认关闭
            "use_gpu": False,
            "auto_start": False,
        }
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, "r", encoding="utf-8") as f:
                    return {**default, **json.load(f)}
            except Exception:
                pass
        return default

    def save_settings(self):
        try:
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, indent=4)
        except Exception:
            pass

    def load_rules(self):
        if os.path.exists(self.rules_file):
            try:
                with open(self.rules_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return DEFAULT_RULES

    def save_rules(self, rules):
        self.rules = rules
        try:
            with open(self.rules_file, "w", encoding="utf-8") as f:
                json.dump(rules, f, indent=4)
        except Exception:
            pass
