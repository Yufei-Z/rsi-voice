#!/bin/zsh
for app in "RSI 语音输入法" "一拍语音输入法" "听写"; do
    if [[ -d "$HOME/Applications/$app.app" ]]; then
        exec /usr/bin/open "$HOME/Applications/$app.app"
    fi
done
echo '尚未安装 RSI 语音输入法。请按 README 构建应用。' >&2
exit 1
