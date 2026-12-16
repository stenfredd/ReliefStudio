Relief Studio · 0.1.0-rc1

Распакуйте архив целиком в отдельную папку. Для Windows используйте
короткий путь, например C:\Relief. Не запускайте программу из ZIP.

Linux x64             ./Relief-Studio
Windows x64           Relief Studio.exe
macOS Apple Silicon   Relief Studio.app

В комплекте есть Python и Blender. Для интерфейса нужен локальный браузер
с WebGL 2. Studio откроется в своём окне Chromium, Chrome или Edge либо
во вкладке системного браузера. Интернет для обработки не нужен.
Сохраните результат до закрытия окна. Для Linux можно создать ярлык
командой ./Relief-Studio --install после переноса в постоянную папку.

Для диагностики запустите в терминале из каталога сборки
Linux      ./Relief-Studio --no-open
Windows    .\python\python.exe -I -B -X utf8 -m relief.studio --no-open
macOS      "./Relief Studio.app/Contents/MacOS/ReliefStudio" --no-open

Откройте напечатанный адрес в браузере на этом компьютере.
В этом режиме остановите программу сочетанием Ctrl+C в терминале.

Это предварительная сборка без подписи издателя. Полная инструкция,
условия лицензирования и ссылки на исходники находятся в README.md,
LICENSE и SOURCES.md. На macOS файлы находятся в Contents/Resources.
