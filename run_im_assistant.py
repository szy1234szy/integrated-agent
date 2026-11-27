from integrated_agent.bootstrap.im_assistant import build_im_assistant


def main() -> None:
    """构建企业微信助手并启动消息接收。"""
    build_im_assistant().run()


if __name__ == "__main__":
    main()

