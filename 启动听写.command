#!/bin/zsh
app="$HOME/Applications/一拍语音输入法.app"
if [[ ! -d "$app" && -d "$HOME/Applications/听写.app" ]]; then
    app="$HOME/Applications/听写.app"
fi
exec /usr/bin/open "$app"
