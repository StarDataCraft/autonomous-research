# 私人提醒 / Private alerts

[GitHub Secrets](https://github.com/StarDataCraft/autonomous-research/settings/secrets/actions) · [SOHO C3 monitor](https://github.com/StarDataCraft/autonomous-research/actions/workflows/soho.yml)

1. 在 Telegram 向官方 @BotFather 发送 /newbot 创建专用机器人。打开新机器人的私聊并发送 /start。
2. 在 GitHub 的 New repository secret 中分别保存 TELEGRAM_BOT_TOKEN 和 TELEGRAM_CHAT_ID。后者是你与机器人的私聊数字 ID，必须为正数。不要把密钥放在代码、截图、聊天或公开网址里。
3. 打开上面的监测页面，点 Run workflow，选择 main，勾选 Test Telegram only，再运行。确认手机收到测试消息。测试不会扫描图像。机器人接受消息不能证明手机已显示提醒。

需要查询个人 ID 时，可在电脑终端运行下方 Python 脚本。脚本只从 Telegram 官方接口读取最近私聊。核对用户名后选择自己的 ID。请使用专用机器人，已启用 webhook 的机器人不适用。

1. Create a dedicated bot with /newbot in Telegram @BotFather. Send /start to the new bot privately.
2. Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID as repository secrets. Use your positive personal chat ID. Never post credentials. The optional local Python snippet below lists private senders from Telegram for a dedicated bot without a webhook. Check the username before selecting your own ID.
3. Run the monitor manually on main with Test Telegram only checked. Verify the message on your device. API acceptance does not prove device delivery.

```python
import getpass, http.client, json
token = getpass.getpass("Bot token: ")
try:
    c = http.client.HTTPSConnection("api.telegram.org", timeout=10)
    c.request("POST", "/bot" + token + "/getUpdates")
    data = json.loads(c.getresponse().read())
    for update in data["result"]:
        chat = update.get("message", {}).get("chat", {})
        if chat.get("type") == "private":
            print(chat.get("username"), chat["id"])
except Exception:
    print("Check bot configuration")
```

仅完整、新鲜的三组十二帧窗口中出现严格标记才发送，每轮最多一条。重复窗口可能再次提醒。未确认坐标不会发送或保存到 GitHub。若配置缺失，真实告警或手动测试会报错。提醒只在扫描完成后触发，无法保证调度时刻、网络延迟或手机送达。不自动申报。

One message per qualifying scan at most. Only strict flags in a complete, fresh scan of three 12-frame windows qualify. Overlapping polls can repeat alerts. Missing secrets fail tests and eligible alerts. No coordinates, automatic claims or guaranteed timing. Only trusted maintainers should have write access to workflows that can use repository secrets.
