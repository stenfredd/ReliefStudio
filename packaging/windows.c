// SPDX-License-Identifier: GPL-3.0-or-later
// Start only the adjacent interpreter, regardless of the working directory.
#include <windows.h>
#include <wchar.h>

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR args, int show) {
    static WCHAR path[32768], command[32768];
    const WCHAR suffix[] = L"python\\pythonw.exe";
    DWORD size = GetModuleFileNameW(NULL, path, ARRAYSIZE(path));
    if (!size || size >= ARRAYSIZE(path) - ARRAYSIZE(suffix)) return 1;
    WCHAR *name = wcsrchr(path, L'\\');
    if (!name) return 1;
    wcscpy(name + 1, suffix);
    if (swprintf(command, ARRAYSIZE(command),
                 L"pythonw.exe -I -B -X utf8 -m relief.studio %ls", args) < 0) return 1;

    STARTUPINFOW startup = { .cb = sizeof(STARTUPINFOW) };
    PROCESS_INFORMATION process;
    if (!CreateProcessW(path, command, NULL, NULL, FALSE, CREATE_NO_WINDOW,
                        NULL, NULL, &startup, &process)) {
        MessageBoxW(NULL, L"Could not start Relief Studio. Extract the complete ZIP first.",
                    L"Relief Studio", MB_ICONERROR);
        return 1;
    }
    CloseHandle(process.hThread);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hProcess);
    if (code) MessageBoxW(NULL, L"Relief Studio stopped. See README.txt for diagnostics.",
                          L"Relief Studio", MB_ICONERROR);
    return (int)code;
}
