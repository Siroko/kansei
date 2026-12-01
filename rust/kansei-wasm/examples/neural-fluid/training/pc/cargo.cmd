@echo off
rem cargo.cmd <cargo args...>: the installed toolchain's cargo (rustup's shims fail over ssh), run in the
rem example's folder with the task's own target dir.
setlocal
set BASE=C:\Users\sirok\fm\kansei-neural-fluid-example
for /d %%T in (C:\Users\sirok\.rustup\toolchains\*-x86_64-pc-windows-msvc) do set KTC=%%T\bin
set PATH=%KTC%;C:\Users\sirok\.cargo\bin;%PATH%
set CARGO=%KTC%\cargo.exe
set RUSTC=%KTC%\rustc.exe
set CARGO_TARGET_DIR=%BASE%\target
cd /d %BASE%\code\rust\kansei-wasm\examples\neural-fluid
"%KTC%\cargo.exe" %*
