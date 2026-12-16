# Relief Studio • GPL-3.0-or-later

Авторский код Relief Studio распространяется на условиях GNU General Public
License версии 3 или любой более поздней версии по вашему выбору. Программа
предоставляется без гарантий в пределах, допускаемых законом. Полный текст
лицензии находится в [LICENSE](LICENSE). Лицензия проекта не меняет лицензии
сторонних компонентов и права на загружаемые модели.

Исходники Studio, тесты, инструкции и сценарии сборки находятся в архиве
`ReliefStudio-0.1.0-rc1-source.tar.gz`, который поставляется на странице
загрузки этой версии. В самих сборках исходники Python и интерфейса также
доступны в каталоге `relief` внутри `site-packages`.

## Сторонние компоненты

- Blender 5.3.1 поставляется как отдельная программа под GNU GPL версии 3 или
  более поздней версии. Сохранены уведомления и лицензии из официальной
  сборки. [Исходники Blender 5.3.1](https://download.blender.org/source/blender-5.3.1.tar.xz)
  и [исходники библиотек серии 5.3](https://download.blender.org/source/blender-with-libraries-5.3.0.tar.xz)
  также доступны отдельными архивами рядом со сборками. Для версии 5.3.1
  используйте код из первого архива и зависимости из второго.
- [CPython 3.14.11](https://www.python.org/ftp/python/3.14.11/Python-3.14.11.tar.xz)
  поставляется в сборке [python-build-standalone 20261215](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215).
  Тексты лицензий поставляются в `licenses/python`.
- Список версий, адреса и контрольные суммы установленных Python-пакетов
  приведены в `packaging/wheels.json`. Уведомления и лицензии находятся
  в каталогах `*.dist-info` и внутри самих библиотек в `site-packages`.
- [Three.js 0.180.0](https://github.com/mrdoob/three.js/tree/r180) и OrbitControls
  распространяются под MIT, шрифт Inter под SIL OFL. Лицензии находятся в
  `relief/studio/web`. Инструкция для повторной сборки находится в
  [relief/studio/README.md](relief/studio/README.md).
- Для запуска Windows используется загрузчик из `packaging/windows.c`.
  [LLVM-MinGW](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261215)
  применяется при сборке, уведомления сохранены в `licenses/llvm-mingw.txt`.

Для macOS корневой каталог с данными приложения — `Contents/Resources`.
В Windows Python-пакеты находятся в `python/Lib/site-packages`, в Linux
и macOS — в `python/lib/python3.14/site-packages`.
