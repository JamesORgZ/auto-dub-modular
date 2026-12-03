"""Playwright Gemini Web translator, Guest Sign-in popup auto-dismisser, prompts & timing-fit shortening."""

import asyncio
import re
from pathlib import Path
from typing import Optional

from playwright.async_api import async_playwright

from auto_hardware import HardwareProfile
from dub_modules import config as cfg
from dub_modules.models import (
    DialogueLine,
    burmese_spoken_char_len,
    extract_voice_tag,
    format_srt_time,
    parse_translated_chunk_locked_to_asr,
    parse_web_reply_to_lines,
)
from dub_modules.script_guards import (
    _is_incomplete_zh_clause,
    _same_speaker_segments,
)


_GUEST_DISMISS_LABELS = (
    "以后再说",
    "暂不登录",
    "保持退出状态",
    "稍后再说",
    "不用了",
    "知道了",
    "全部拒绝",
    "全部接受",
    "以後再說",
    "暫不登入",
    "保持登出狀態",
    "稍後再說",
    "Stay signed out",
    "Maybe later",
    "Not now",
    "No thanks",
    "Continue without signing in",
    "Reject all",
    "Accept all",
    "Got it",
    "Dismiss",
    "နောက်မှ",
    "မလုပ်တော့ပါ",
)

_GUEST_SIGNIN_DIALOG_HINTS = (
    "登录即可解锁",
    "登入即可解鎖",
    "登录",
    "sign in",
    "log in",
    "unlock more features",
)

_GUEST_SIGNIN_CONFIRM_LABELS = {"登录", "登入", "sign in", "log in"}

async def _dismiss_guest_signin_popup(page) -> bool:
    """
    Gemini Web Guest Mode မှာ ပေါ်လာတတ်တဲ့ Sign-in Popup
    (ဥပမာ '登录即可解锁更多功能' -> '以后再说' / 'Stay signed out' / 'Maybe later')
    ကို အလိုအလျောက် ငြင်းပိတ်ပေးခြင်း။
    """
    dismissed = False
    modal_scopes = (
        "mat-dialog-container",
        "[role='dialog']",
        "[role='alertdialog']",
        ".cdk-overlay-container",
    )

    # 1. Fast exact/scoped button match inside modal/overlay containers
    for scope in modal_scopes:
        try:
            scope_loc = page.locator(scope)
            if await scope_loc.count() == 0:
                continue
        except Exception:
            continue

        for label in _GUEST_DISMISS_LABELS:
            for btn_sel in (
                f"{scope} button:text-is('{label}')",
                f"{scope} button:has-text('{label}')",
                f"{scope} [role='button']:has-text('{label}')",
            ):
                try:
                    btn = page.locator(btn_sel).first
                    if await btn.count() > 0 and await btn.is_visible():
                        await btn.click(timeout=1500)
                        print(f"  -> [Guest Popup] Auto-dismissed sign-in popup ('{label}').")
                        await asyncio.sleep(0.4)
                        return True
                except Exception:
                    pass

    # 2. Global exact button match for unmistakable decline labels (handles shadow/non-standard overlays)
    for label in (
        "以后再说",
        "以後再說",
        "暂不登录",
        "保持退出状态",
        "Stay signed out",
        "Maybe later",
        "Not now",
        "No thanks",
        "Continue without signing in",
    ):
        try:
            btn = page.locator(f"button:text-is('{label}')").first
            if await btn.count() > 0 and await btn.is_visible():
                await btn.click(timeout=1500)
                print(f"  -> [Guest Popup] Auto-dismissed sign-in popup ('{label}').")
                await asyncio.sleep(0.4)
                return True
        except Exception:
            pass

    # 3. Structural fallback: if a sign-in dialog is visible, click its non-sign-in button or press Escape
    for dlg_sel in ("mat-dialog-container", "[role='dialog']", "[role='alertdialog']"):
        try:
            dlg = page.locator(dlg_sel).last
            if await dlg.count() == 0 or not await dlg.is_visible():
                continue
            dlg_txt = (await dlg.inner_text()).strip().lower()
            if not any(h in dlg_txt for h in _GUEST_SIGNIN_DIALOG_HINTS):
                continue

            btns = dlg.locator("button, [role='button']")
            b_cnt = await btns.count()
            for bi in range(b_cnt):
                b = btns.nth(bi)
                if not await b.is_visible():
                    continue
                b_txt = (await b.inner_text()).strip().lower()
                if b_txt and b_txt not in _GUEST_SIGNIN_CONFIRM_LABELS and "sign in" not in b_txt:
                    await b.click(timeout=1500)
                    print(f"  -> [Guest Popup] Auto-dismissed dialog button ('{b_txt}').")
                    await asyncio.sleep(0.4)
                    return True

            await page.keyboard.press("Escape")
            print("  -> [Guest Popup] Dismissed sign-in dialog via Escape.")
            await asyncio.sleep(0.4)
            dismissed = True
            break
        except Exception:
            pass

    return dismissed

async def _find_prompt_box(page):
    await _dismiss_guest_signin_popup(page)
    for sel in [
        "div.ql-editor[contenteditable='true']",
        "rich-textarea div[contenteditable='true']",
        "div[contenteditable='true'][role='textbox']",
        "textarea",
    ]:
        loc = page.locator(sel).first
        if await loc.count() > 0 and await loc.is_visible():
            return loc
    raise RuntimeError("Gemini prompt box not found.")

async def _ensure_pro_model(page) -> None:
    if not cfg.AUTO_SELECT_PRO:
        return
    try:
        switcher = None
        for sel in [
            "button[data-test-id='bard-mode-menu-button']",
            "bard-mode-switcher button",
            "button:has-text('Auto')",
            "button:has-text('Fast')",
            "button:has-text('Flash')",
            "button:has-text('Thinking')",
            "button:has-text('自动')",
            "button:has-text('快速')",
        ]:
            loc = page.locator(sel).last
            if await loc.count() > 0 and await loc.is_visible():
                txt = (await loc.inner_text()).strip()
                if "pro" in txt.lower():
                    print("  -> Gemini model is already set to Pro.")
                    return
                switcher = loc
                break

        if not switcher:
            return

        await switcher.click(timeout=2000)
        await asyncio.sleep(0.8)

        for opt_sel in [
            "[role='menuitem']:has-text('Pro')",
            "[role='option']:has-text('Pro')",
            "button:has-text('Pro')",
        ]:
            opt = page.locator(opt_sel).first
            if await opt.count() > 0 and await opt.is_visible():
                await opt.click(timeout=2000)
                await asyncio.sleep(0.8)
                print("  -> Switched Gemini model to Pro!")
                return

        await page.keyboard.press("Escape")
    except Exception:
        pass

async def _upload_video_to_gemini_web(page, video_path: Path) -> None:
    print(f"  -> Uploading {video_path.name} to Gemini Web...")
    await asyncio.sleep(1.5)

    file_inputs = page.locator("input[type='file']")
    if await file_inputs.count() > 0:
        try:
            await file_inputs.first.set_input_files(
                str(video_path.resolve()), timeout=10000
            )
            await asyncio.sleep(5)
            return
        except Exception:
            pass

    trigger_selectors = [
        "button[data-test-id*='upload']",
        "button.upload-card-button",
        "uploader button",
        "button:has(mat-icon[fonticon='add'])",
        "button:has(mat-icon[data-mat-icon-name='add'])",
        "button:has(mat-icon[fonticon='add_2'])",
        "button:has(mat-icon[data-mat-icon-name='add_2'])",
        "button:has(mat-icon:text-is('add'))",
        "button[aria-label*='upload' i]",
        "button[aria-label*='add' i]",
        "button[aria-label*='file' i]",
        "button[aria-label*='上传']",
        "button[aria-label*='添加']",
    ]

    clicked_trigger = False
    for sel in trigger_selectors:
        loc = page.locator(sel)
        cnt = await loc.count()
        for idx in range(cnt):
            btn = loc.nth(idx)
            if await btn.is_visible():
                try:
                    await btn.click(timeout=2000)
                    await asyncio.sleep(1.0)
                    clicked_trigger = True
                    break
                except Exception:
                    pass
        if clicked_trigger:
            break

    if await file_inputs.count() > 0:
        try:
            await file_inputs.first.set_input_files(
                str(video_path.resolve()), timeout=10000
            )
            await asyncio.sleep(5)
            return
        except Exception:
            pass

    menu_selectors = [
        "button[data-test-id='local-images-files-uploader-button']",
        "[role='menuitem']:has-text('上传文件')",
        "button:has-text('上传文件')",
        "[role='menuitem']:has-text('Upload')",
        "button:has-text('Upload file')",
        "span:has-text('Upload file')",
    ]
    for sel in menu_selectors:
        item = page.locator(sel).first
        if await item.count() > 0 and await item.is_visible():
            try:
                async with page.expect_file_chooser(timeout=10000) as fc_info:
                    await item.click()
                fc = await fc_info.value
                await fc.set_files(str(video_path.resolve()))
                await asyncio.sleep(5)
                return
            except Exception:
                pass

    print("\n  [Manual Upload Fallback] ဖိုင်တင်ခလုတ် Auto ရှာမတွေ့ပါ။")
    print(f"  Browser ထဲကို ဒီဖိုင်လေး ဆွဲထည့်ပေးပါ: {video_path.resolve()}")
    input("  ဖိုင်တင်ပြီးသွားရင် app.py က Continue ခလုတ် (သို့) Enter နှိပ်ပါ...")

async def _is_gemini_generating(page) -> bool:
    stop_selectors = [
        "button[aria-label*='Stop' i]",
        "button[aria-label*='停止']",
        "button:has(mat-icon[fonticon='stop'])",
        "button:has(mat-icon[data-mat-icon-name='stop'])",
        "button.stop-button",
    ]
    for sel in stop_selectors:
        loc = page.locator(sel).last
        try:
            if await loc.count() > 0 and await loc.is_visible():
                return True
        except Exception:
            pass
    return False

async def _read_latest_gemini_reply(page, response_selectors: list[str]) -> str:
    best_text = ""
    for sel in response_selectors:
        loc = page.locator(sel)
        cnt = await loc.count()
        if cnt > 0:
            try:
                txt = (await loc.nth(cnt - 1).inner_text()).strip()
                if len(txt) > len(best_text):
                    best_text = txt
            except Exception:
                pass
    return best_text

_GEMINI_REFUSAL_PHRASES = (
    "我只是一个语言模型",
    "我只是一個語言模型",
    "无法提供这方面的帮助",
    "無法提供這方面的幫助",
    "无法为你提供帮助",
    "无法为您提供帮助",
    "无法回答这个问题",
    "我无法帮助你",
    "我无法满足",
    "我无法处理",
    "我无法完成",
    "作为人工智能",
    "作為人工智能",
    "作为大语言模型",
    "出了点问题",
    "发生错误",
    "请稍后再试",
    "i'm just a language model",
    "i am just a language model",
    "as an ai language model",
    "i'm a text-based ai",
    "cannot assist with that",
    "can't help with that",
    "cannot help with that",
    "unable to help with that",
    "i can't assist with that",
    "something went wrong",
    "i encountered an error",
    "could you try again",
    "i ran into an error",
    "an error occurred",
    "try something else",
    "encountering an error",
    "having a hard time fulfilling",
    "against my guidelines",
    "there was a problem",
    "please try again",
    "ဘာသာစကားမော်ဒယ်",
)

_RETRY_MENU_LABELS = (
    "重试",
    "重試",
    "Try again",
    "Retry",
    "Regenerate",
    "重新生成",
)


def _is_gemini_refusal_reply(text: str) -> bool:
    """
    Detects Gemini canned refusal / glitch replies such as:
    '我只是一个语言模型，无法提供这方面的帮助。' or 'I'm just a language model...'
    Never flags genuine SRT/pipe-formatted translation replies.
    """
    t = (text or "").strip()
    if not t:
        return False
    # Real SRT or pipe-formatted shorten replies are never refusals
    if "-->" in t or t.count("|") >= 2:
        return False
    low = t.lower()
    if len(t) <= 220 and any(p in low for p in _GEMINI_REFUSAL_PHRASES):
        return True
    # Gemini keeps rewording its glitch replies; catch the whole family:
    # a short reply mentioning an error + encounter/try is never a translation.
    if len(t) <= 220 and "error" in low and (
        "encounter" in low or "try something else" in low or "try again" in low
    ):
        return True
    return False


_SCENE_MISSING_PHRASES = (
    "paste the entire", "paste the full", "share the full",
    "send over the full", "haven't come through", "have not come through",
    "still haven't", "got cut off", "cut off before reaching",
    "please paste", "please share", "please send the",
    "did not come through", "didn't come through",
)


def _is_scene_missing_reply(text: str) -> bool:
    """Gemini answers like this when the prompt arrived in fragments
    and the actual scene lines never reached it. Never a translation."""
    t = (text or "").strip()
    if not t or len(t) > 700:
        return False
    if "-->" in t or t.count("|") >= 2:
        return False
    low = t.lower().replace(chr(8217), "'")
    return any(p in low for p in _SCENE_MISSING_PHRASES)


async def _click_gemini_retry_button(page) -> bool:
    """
    Automatically clicks the Gemini Web Redo / Retry button (circular arrow icon under the latest
    model response) and, if a dropdown menu opens (e.g. '详尽一点 / 简短一点 / 重试'), clicks '重试' / 'Try again'.
    """
    await _dismiss_guest_signin_popup(page)

    # First check if the retry dropdown menu is ALREADY open
    async def _click_retry_menu_item() -> bool:
        menu_scopes = (
            "[role='menu']",
            ".mat-mdc-menu-panel",
            ".cdk-overlay-container",
        )
        for scope in menu_scopes:
            for lbl in _RETRY_MENU_LABELS:
                for sel in (
                    f"{scope} [role='menuitem']:has-text('{lbl}')",
                    f"{scope} button:text-is('{lbl}')",
                    f"{scope} button:has-text('{lbl}')",
                ):
                    try:
                        loc = page.locator(sel).last
                        if await loc.count() > 0 and await loc.is_visible():
                            await loc.click(timeout=2500)
                            print(f"  -> [Gemini Auto-Retry] Clicked menu item '{lbl}'!")
                            return True
                    except Exception:
                        pass
        for lbl in ("重试", "重試", "Try again", "Retry"):
            try:
                loc = page.locator(f"button:has-text('{lbl}'), [role='menuitem']:has-text('{lbl}')").last
                if await loc.count() > 0 and await loc.is_visible():
                    await loc.click(timeout=2500)
                    print(f"  -> [Gemini Auto-Retry] Clicked '{lbl}'!")
                    return True
            except Exception:
                pass
        return False

    if await _click_retry_menu_item():
        return True

    # Find and click the Redo / Refresh circular-arrow icon button on the latest model response
    icon_selectors = [
        "model-response button[aria-label*='重试']",
        "model-response button[aria-label*='重試']",
        "model-response button[aria-label*='重新生成']",
        "model-response button[aria-label*='Redo' i]",
        "model-response button[aria-label*='Retry' i]",
        "model-response button[aria-label*='Regenerate' i]",
        "model-response button[aria-label*='Try again' i]",
        "model-response button[data-test-id*='regenerate' i]",
        "model-response button[data-test-id*='redo' i]",
        "model-response button:has(mat-icon[fonticon='refresh'])",
        "model-response button:has(mat-icon[data-mat-icon-name='refresh'])",
        "model-response button:has(mat-icon[fonticon='redo'])",
        "model-response button:has(mat-icon[data-mat-icon-name='redo'])",
        "model-response button:has(mat-icon[fonticon='replay'])",
        "model-response button:has(mat-icon[data-mat-icon-name='replay'])",
        "model-response button:has(mat-icon:text-is('refresh'))",
        "model-response button:has(mat-icon:text-is('redo'))",
        "button[aria-label*='重试']",
        "button[aria-label*='Redo' i]",
        "button[aria-label*='Retry' i]",
        "button[aria-label*='Try again' i]",
        "button:has(mat-icon[fonticon='refresh'])",
        "button:has(mat-icon[data-mat-icon-name='refresh'])",
    ]

    clicked_icon = False
    for sel in icon_selectors:
        try:
            loc = page.locator(sel)
            cnt = await loc.count()
            if cnt == 0:
                continue
            btn = loc.nth(cnt - 1)
            try:
                await btn.scroll_into_view_if_needed(timeout=1500)
            except Exception:
                pass
            if await btn.is_visible():
                await btn.click(timeout=2500)
                clicked_icon = True
                print(f"  -> [Gemini Auto-Retry] Clicked Retry icon ({sel})...")
                break
        except Exception:
            continue

    if not clicked_icon:
        return False

    await asyncio.sleep(0.8)
    # If clicking the icon opened the submenu (详尽一点 / 简短一点 / 重试), click 重试 / Try again!
    if await _click_retry_menu_item():
        return True

    # Otherwise, check if clicking the icon directly started regeneration
    await asyncio.sleep(0.6)
    return True


async def _submit_prompt_to_box(page, prompt_text: str, wait_for_upload: bool) -> None:
    """Place the prompt in Gemini's composer as ONE atomic block, verify
    the WHOLE text (head AND tail) is in the box, then send.

    v5 (Pip): the original fill() never registered in the current UI
    (chat stayed empty), and the later fallback typed with
    keyboard.type() - which turns every newline into an Enter keypress,
    and Enter SENDS in Gemini's composer - so long prompts arrived as
    fragments and Gemini kept replying that the scene lines never came
    through (seen live 2026-12-04). This version only uses atomic
    insertion methods (clipboard paste, execCommand insertText,
    keyboard.insertText - none of them dispatch Enter), and never falls
    back to per-key typing.
    """
    await _dismiss_guest_signin_popup(page)
    box = await _find_prompt_box(page)
    try:
        await box.click(timeout=4000)
    except Exception:
        await _dismiss_guest_signin_popup(page)
        box = await _find_prompt_box(page)
        await box.click(timeout=5000)

    flat = " ".join(prompt_text.split())
    head_probe = flat[:40]
    tail_probe = flat[-40:]

    async def _box_holds_whole_prompt() -> bool:
        try:
            txt = " ".join((await box.inner_text() or "").split())
        except Exception:
            return False
        return (
            head_probe in txt
            and tail_probe in txt
            and len(txt) >= int(len(flat) * 0.9)
        )

    async def _clear_box() -> None:
        try:
            await box.click(timeout=3000)
            await page.keyboard.press("Control+A")
            await page.keyboard.press("Delete")
        except Exception:
            pass

    async def _fill_via_paste() -> bool:
        try:
            try:
                await page.context.grant_permissions(
                    ["clipboard-read", "clipboard-write"],
                    origin="https://gemini.google.com",
                )
            except Exception:
                pass
            await page.evaluate(
                "(text) => navigator.clipboard.writeText(text)", prompt_text
            )
            await box.click(timeout=3000)
            await page.keyboard.press("Control+V")
            await asyncio.sleep(0.6)
            return await _box_holds_whole_prompt()
        except Exception:
            return False

    async def _fill_via_insert_text() -> bool:
        try:
            await page.evaluate(
                "([el, text]) => { el.focus(); return document.execCommand('insertText', false, text); }",
                [box, prompt_text],
            )
            await asyncio.sleep(0.5)
            return await _box_holds_whole_prompt()
        except Exception:
            return False

    async def _fill_via_insert_text_api() -> bool:
        try:
            await box.click(timeout=3000)
            await page.keyboard.insert_text(prompt_text)
            await asyncio.sleep(0.5)
            return await _box_holds_whole_prompt()
        except Exception:
            return False

    landed = await _fill_via_paste()
    if not landed:
        await _clear_box()
        landed = await _fill_via_insert_text()
    if not landed:
        await _clear_box()
        landed = await _fill_via_insert_text_api()

    if not landed:
        print("  -> [Gemini Send FAILED] prompt could not be placed in the chat box as one block.")
        print("     Browser ထဲမှာ prompt ကို ကိုယ်တိုင် paste လုပ်ပြီး Send နှိပ်ပါ,")
        print("     Gemini ဖြေပြီးရင် Web Studio က Send Enter နှိပ်ပါ။")
        return
    send_btn = page.locator(
        "button[aria-label*='send' i], button[aria-label*='发送'], button.send-button"
    ).last

    ready_to_send = False
    max_send_wait = 120 if wait_for_upload else 15
    for sec in range(max_send_wait):
        await _dismiss_guest_signin_popup(page)
        try:
            if (
                await send_btn.count() > 0
                and await send_btn.is_visible()
                and await send_btn.is_enabled()
                and (await send_btn.get_attribute("aria-disabled")) != "true"
            ):
                ready_to_send = True
                break
        except Exception:
            pass
        if wait_for_upload and sec > 0 and sec % 15 == 0:
            print(f"  -> Waiting for video upload to finish... ({sec}s)")
        await asyncio.sleep(1)

    if ready_to_send:
        try:
            await send_btn.click(timeout=4000)
        except Exception:
            await _dismiss_guest_signin_popup(page)
            try:
                await send_btn.click(timeout=4000)
            except Exception:
                await page.keyboard.press("Enter")
    # Verify the sent user message holds the tail of the prompt too.
    # (Gemini collapses long messages visually, so a miss here only
    # warns - the waiter's scene-missing resubmit is the safety net.)
    await asyncio.sleep(3)
    sent_whole = False
    for sel in ("user-query", "[data-message-author-role='user']", ".user-query-bubble"):
        try:
            loc = page.locator(sel)
            cnt = await loc.count()
            if cnt > 0:
                bubble = " ".join((await loc.nth(cnt - 1).inner_text() or "").split())
                if tail_probe in bubble:
                    sent_whole = True
                break
        except Exception:
            pass
    if not sent_whole:
        print("  -> [Gemini Send Warn] sent message may be incomplete - if Gemini asks for the scene, the waiter resubmits the whole prompt.")
async def _send_prompt_and_get_reply(
    page,
    prompt_text: str,
    wait_for_upload: bool = True,
) -> str:
    response_selectors = [
        "model-response message-content",
        "message-content",
        "model-response",
        ".markdown",
        "[data-message-author-role='model']",
    ]
    prev_reply = await _read_latest_gemini_reply(page, response_selectors)

    await _submit_prompt_to_box(page, prompt_text, wait_for_upload=wait_for_upload)
    print("  -> Prompt sent to Gemini Web. Waiting for response...")

    last_text = ""
    stable_ticks = 0
    refusal_stable_ticks = 0
    refusal_retries = 0
    max_refusal_retries = 3
    scene_retries = 0
    scene_stable_ticks = 0
    max_scene_retries = 2
    allow_same_as_prev = False
    elapsed = 0.0
    hard_limit = cfg.MAX_WAIT_SECONDS + 300
    poll_sec = 1.5 if not wait_for_upload else 3.0

    while elapsed < hard_limit:
        await asyncio.sleep(poll_sec)
        elapsed += poll_sec

        await _dismiss_guest_signin_popup(page)
        generating = await _is_gemini_generating(page)
        current_text = await _read_latest_gemini_reply(page, response_selectors)

        # Auto-detect canned Gemini refusal (e.g. '我只是一个语言模型，无法提供这方面的帮助。')
        # and automatically click the Retry (重试 / Try again) button!
        is_new_reply = bool(current_text) and (allow_same_as_prev or current_text != prev_reply)

        # Prompt arrived fragmented -> Gemini asks for the scene instead
        # of translating. Redo cannot fix that; resubmit the WHOLE prompt.
        if is_new_reply and _is_scene_missing_reply(current_text) and not generating:
            scene_stable_ticks += 1
            if scene_stable_ticks >= 2:
                if scene_retries < max_scene_retries:
                    scene_retries += 1
                    print(
                        f"  -> [Gemini Scene Missing] Gemini never received the full scene "
                        f"-> resubmitting whole prompt ({scene_retries}/{max_scene_retries})..."
                    )
                    await _submit_prompt_to_box(page, prompt_text, wait_for_upload=False)
                    await asyncio.sleep(2.5)
                    prev_reply = current_text
                    last_text = ""
                    stable_ticks = 0
                    scene_stable_ticks = 0
                    allow_same_as_prev = True
                    continue
                else:
                    print("  -> [Gemini Scene Missing Warn] still incomplete after resubmits.")
                    return current_text
        else:
            scene_stable_ticks = 0

        if is_new_reply and _is_gemini_refusal_reply(current_text) and not generating:
            refusal_stable_ticks += 1
            if refusal_stable_ticks >= 2:
                if refusal_retries < max_refusal_retries:
                    refusal_retries += 1
                    print(
                        f"  -> [Gemini Refusal Detected] '{current_text[:50]}' "
                        f"-> Auto-Retrying ({refusal_retries}/{max_refusal_retries})..."
                    )
                    clicked = await _click_gemini_retry_button(page)
                    if not clicked:
                        print("  -> [Gemini Auto-Retry] Retry button not found -> re-submitting prompt...")
                        await _submit_prompt_to_box(page, prompt_text, wait_for_upload=False)

                    # Give Gemini a moment to start regenerating
                    await asyncio.sleep(2.5)
                    prev_reply = current_text
                    last_text = ""
                    stable_ticks = 0
                    refusal_stable_ticks = 0
                    allow_same_as_prev = True
                    continue
                else:
                    print(
                        f"  -> [Gemini Refusal Warn] Still refused after {max_refusal_retries} auto-retries."
                    )
                    return current_text
        else:
            refusal_stable_ticks = 0

        if is_new_reply and not _is_gemini_refusal_reply(current_text) and (
            "-->" in current_text or "|" in current_text or len(current_text) > 35
        ):
            if current_text == last_text and not generating:
                stable_ticks += 1
                if stable_ticks >= 3:
                    return current_text
            else:
                last_text = current_text
                stable_ticks = 0

        if int(elapsed) % 15 == 0 and elapsed >= 15:
            status = "generating..." if generating else "waiting..."
            print(
                f"  -> Waiting for Gemini Web reply... ({int(elapsed)}s | {status} | {len(current_text)} chars)"
            )

        if elapsed >= cfg.MAX_WAIT_SECONDS and not generating:
            break

    if last_text and last_text != prev_reply:
        return last_text

    print("\n  [Wait Fallback] Chrome ထဲမှာ Gemini ဖြေပြီးသွားရင် Continue (သို့) Enter နှိပ်ပါ...")
    input("  Press Enter after Gemini finishes replying...")
    manual_text = await _read_latest_gemini_reply(page, response_selectors)
    if manual_text and manual_text != prev_reply:
        return manual_text
    raise TimeoutError("Gemini Web response timed out.")

def _compute_segment_budget(seg: dict, next_seg: Optional[dict]) -> tuple[float, int]:
    s_sec = float(seg["start_sec"])
    e_sec = float(seg["end_sec"])
    base_dur = max(0.50, e_sec - s_sec)
    if next_seg is not None:
        gap = max(0.0, float(next_seg["start_sec"]) - e_sec)
        avail_dur = base_dur + min(0.30, gap * 0.65)
    else:
        avail_dur = base_dur + 0.35
    max_chars = max(10, int(round(avail_dur * cfg.BURMESE_CHARS_PER_SEC_BUDGET)))
    return round(avail_dur, 2), max_chars

def build_zh_srt_translation_prompt(
    chunk_segments: list[dict],
    next_after_chunk: Optional[dict] = None,
    prev_context_lines: Optional[list[DialogueLine]] = None,
) -> str:
    """
    Context-Aware & Faithful Chinese -> Spoken Burmese Translation Prompt:
    - Enforces Same-Speaker Continuation Rule (prevents hallucinating fake replies like 'ဘာလဲ' mid-sentence)
    - Keeps character names & gender honorifics accurate (never calls a female character ကို...)
    - Filters out accidental background song lyrics / noise via [SKIP_BGM]
    """
    prev_block = ""
    if prev_context_lines:
        ctx_rows = []
        for pl in prev_context_lines[-5:]:
            spk = f"{'M' if pl.gender == 'male' else 'F'}{pl.speaker_slot}"
            mono = " [INNER]" if pl.is_inner_monologue else ""
            ctx_rows.append(f"  - [{spk}]{mono} ZH: {pl.chinese_text} => MY: {pl.burmese_text}")
        prev_block = (
            "PREVIOUS SCENE CONTEXT (for continuity of names, genders, pronouns, and plot ONLY — DO NOT re-translate these):\n"
            + "\n".join(ctx_rows)
            + "\n\n"
        )

    srt_lines = []
    has_ai_speakers = any(s.get("speaker_label") for s in chunk_segments)

    # Detect cross-line same-speaker continuations so Gemini translates them as ONE flowing Burmese sentence
    cont_next: dict[int, int] = {}
    cont_prev: dict[int, int] = {}
    for i in range(len(chunk_segments) - 1):
        a = chunk_segments[i]
        b = chunk_segments[i + 1]
        gap = float(b["start_sec"]) - float(a["end_sec"])
        same_spk = _same_speaker_segments(a, b) or (
            not has_ai_speakers and gap <= 0.65 and _is_incomplete_zh_clause(str(a.get("text", "")))
        )
        if same_spk and gap <= cfg.CROSS_LINE_CONT_MAX_GAP_SEC:
            if _is_incomplete_zh_clause(str(a.get("text", ""))) or gap <= 0.45:
                cont_next[i] = int(b["index"])
                cont_prev[i + 1] = int(a["index"])

    for i, seg in enumerate(chunk_segments):
        idx = int(seg["index"])
        t_start = format_srt_time(float(seg["start_sec"]))
        t_end = format_srt_time(float(seg["end_sec"]))
        zh_txt = str(seg.get("text", "")).strip()
        nxt = chunk_segments[i + 1] if i + 1 < len(chunk_segments) else next_after_chunk

        meta_parts: list[str] = []
        if seg.get("speaker_label"):
            conf_tag = "" if seg.get("f0_gender_confident", False) else "?"
            meta_parts.append(f"Speaker: {seg['speaker_label']}{conf_tag}")
        if i in cont_prev and i in cont_next:
            meta_parts.append(f"CONT {cont_prev[i]} -> {cont_next[i]}")
        elif i in cont_next:
            meta_parts.append(f"CONT -> {cont_next[i]}")
        elif i in cont_prev:
            meta_parts.append(f"CONT FROM {cont_prev[i]}")
        if seg.get("is_inner_monologue"):
            meta_parts.append("INNER MONOLOGUE")
        if seg.get("emotion") and str(seg.get("emotion")).upper() != "NEUTRAL":
            meta_parts.append(f"Emo: {str(seg['emotion']).upper()}")
        if cfg.ENABLE_GEMINI_TIMING_FIT:
            avail_dur, max_chars = _compute_segment_budget(seg, nxt)
            meta_parts.append(f"Time: {avail_dur:.1f}s | Max ~{max_chars} chars")

        header = f"{idx} [{' | '.join(meta_parts)}]" if meta_parts else f"{idx}"
        srt_lines.append(f"{header}\n{t_start} --> {t_end}\n{zh_txt}")

    zh_srt_block = "\n\n".join(srt_lines)

    speaker_rule = (
        "2. ACCURATE SPEAKERS, CROSS-LINE FLOW (CHINESE SVO -> BURMESE SOV) & HONORIFICS:\n"
        "   - Each block includes `Speaker: M1/F1` (if marked with `?`, verify gender from dialogue context and correct `[M1]`/`[F1]` if needed).\n"
        "   - CROSS-LINE SENTENCE FLOW RULE (VERY IMPORTANT): NEVER translate Chinese line-by-line mechanically! Chinese is SVO while Burmese is SOV. Whenever consecutive lines belong to the SAME speaker (especially marked `CONT -> N` / `CONT FROM M`), read ALL linked Chinese lines TOGETHER as ONE complete sentence first, translate the complete meaning into natural spoken Burmese, and then split the Burmese smoothly at a natural breath pause across those exact line indices (keeping the SAME speaker tag on each).\n"
        "     * Example — Linked Chinese lines: `1: 我昨天跟林三木去` + `2: 游乐场玩了一整天。`\n"
        "       BAD (choppy literal): `1: ငါ မနေ့က လင်းဆန်းမုနဲ့ သွား` / `2: ကစားကွင်းမှာ တစ်နေကုန် ဆော့ခဲ့တယ်။`\n"
        "       GOOD (natural combined flow): `1: မနေ့က လင်းဆန်းမုနဲ့ ကစားကွင်းသွားပြီး` / `2: တစ်နေကုန် ဆော့ခဲ့တာလေ။`\n"
        "     * NEVER add a period `။` in the middle of a linked sentence, and NEVER invent a fake reply like `ဘာလဲ` when the same speaker just pauses after calling a name!\n"
        "   - STRICT GENDER HONORIFICS ON NAMES: NEVER blindly add `ကို` to Chinese nicknames like `小堂`, `小鱼儿`, `小雅`, `若晴`. Check the character's gender from context first.\n"
        "   - Strictly match Burmese pronouns to speaker gender:\n"
        "     * Female speaker: `ကျွန်မ`/`ရှင်` or `ငါ`/`နင်`. NEVER `ကျွန်တော်`.\n"
        "     * Male speaker: `ငါ`/`မင်း` or `ကျွန်တော်`/`ခင်ဗျား/မင်း`. NEVER `ကျွန်မ` or `ရှင်`.\n"
        "   - For `INNER MONOLOGUE` lines, translate as natural reflective inner thoughts.\n"
        if has_ai_speakers
        else (
            "2. Prefix EACH Burmese line with an accurate `[M1]`/`[F1]` speaker tag based on story context and strict gender pronouns. "
            "For consecutive lines from the same speaker (marked `CONT ->`/`CONT FROM`), read them TOGETHER as one sentence and translate smoothly into natural Burmese SOV flow across those lines.\n"
        )
    )

    timing_rule = (
        "4. NATURAL SPOKEN FLOW + TIMING-FIT: Stay close to `Max ~YY chars` using crisp, natural spoken Burmese "
        "(အပြောစကားစစ်စစ်: တယ်/မယ်/ဘူး/လဲ/နော်/ပေါ့/ပါ). Avoid stiff literary Burmese (`ဖြစ်ပါသည်`, `ပြုလုပ်`) AND avoid robotic truncated stubs.\n"
        if cfg.ENABLE_GEMINI_TIMING_FIT
        else "4. Keep each line crisp, flowing, and natural for Burmese dubbing.\n"
    )

    return (
        "You are a master Chinese-to-Burmese short drama localization director. "
        "Read the ENTIRE scene below first to understand the plot, character cast/genders, and tone before translating.\n\n"
        "CRITICAL TRANSLATION RULES:\n"
        "1. 100% FAITHFUL TO CHINESE MEANING + ASR TYPO REPAIR:\n"
        "   - Translate the TRUE meaning of the Chinese dialogue in context — never hallucinate or translate literally into nonsense "
        "(e.g., `管够` = `အဝစားရမယ်/လုံလောက်အောင်ကျွေးမယ်`; `好多肉` = `အသားတွေအများကြီးပဲ`; `十年前` = `လွန်ခဲ့တဲ့ ဆယ်နှစ်က`).\n"
        "   - If ASR mishears a homophone (错别字), use the surrounding scene context to infer the real Chinese phrase and translate accurately.\n"
        "   - BGM/NOISE FILTER: If a line is clearly accidental background song lyrics or random footstep noise (not spoken dialogue), output `[SKIP_BGM]` as its text.\n"
        "   - Keep every character's Burmese transliterated name 100% consistent throughout.\n"
        f"{speaker_rule}"
        "3. FORMAT & EMOTION TAG: Keep EVERY exact index number (plain number only on the index line) and exact timestamp (`start --> end`) unchanged.\n"
        "   - Format each dialogue line as: `[F1] (emotion) မြန်မာစကား`\n"
        "   - Emotion choices: `(normal)`, `(angry)`, `(furious)`, `(crying)`, `(sad)`, `(whisper)`, `(soft)`, `(mocking)`, `(cold)`, `(panicked)`, `(surprised)`, `(cute)`, `(sweet)`, `(happy)`, `(excited)`.\n"
        f"{timing_rule}"
        "5. Output ONLY the translated Burmese SRT directly as plain text (no intro, no markdown explanations).\n\n"
        f"{prev_block}"
        f"{zh_srt_block}"
    )

def build_shorten_overlong_prompt(overlong_items: list[tuple[int, float, int, DialogueLine]]) -> str:
    rows = []
    for idx, dur, max_c, line in overlong_items:
        emo = f"({line.emotion_tag}) " if line.emotion_tag else ""
        zh_ref = f" | ZH: {line.chinese_text}" if line.chinese_text else ""
        rows.append(
            f"{idx} | [Time: {dur:.1f}s | MUST be <= {max_c} chars]{zh_ref} | MY: {emo}{line.burmese_text}"
        )
    block = "\n".join(rows)
    return (
        "These Burmese dubbing lines are TOO LONG for their video timestamps. "
        "Tighten ONLY the lines below into shorter, punchy spoken Burmese that strictly fits `<= XX chars` "
        "WITHOUT changing or losing the original Chinese (`ZH:`) meaning.\n"
        "Output ONLY one line per item in exact format: `INDEX | (emotion) shorter Burmese text`\n\n"
        f"{block}"
    )

async def _auto_shorten_overlong_chunk(
    page,
    chunk_lines: list[DialogueLine],
    chunk_segments: list[dict],
    next_after_chunk: Optional[dict],
) -> list[DialogueLine]:
    if not (cfg.ENABLE_GEMINI_TIMING_FIT and cfg.AUTO_SHORTEN_LONG_LINES_WITH_GEMINI):
        return chunk_lines

    seg_map = {int(s["index"]): (i, s) for i, s in enumerate(chunk_segments)}
    overlong: list[tuple[int, float, int, DialogueLine]] = []
    line_by_idx: dict[int, DialogueLine] = {}

    for pos, line in enumerate(chunk_lines):
        matched_idx = None
        avail_dur = max(0.5, line.end_sec - line.start_sec)
        for seg_idx, (s_pos, seg) in seg_map.items():
            if abs(float(seg["start_sec"]) - line.start_sec) < 0.05:
                matched_idx = seg_idx
                nxt = (
                    chunk_segments[s_pos + 1]
                    if s_pos + 1 < len(chunk_segments)
                    else next_after_chunk
                )
                avail_dur, max_c = _compute_segment_budget(seg, nxt)
                break
        if matched_idx is None:
            matched_idx = pos + 1
            max_c = max(10, int(round(avail_dur * cfg.BURMESE_CHARS_PER_SEC_BUDGET)))

        line_by_idx[matched_idx] = line
        cur_len = burmese_spoken_char_len(line.burmese_text)
        if cur_len > max(18, int(round(max_c * 1.35))):
            overlong.append((matched_idx, avail_dur, max_c, line))

    if not overlong:
        return chunk_lines

    print(
        f"  -> [Timing-Fit 2nd Pass] စာရှည်နေသော {len(overlong)} ကြောင်းကို မူရင်းအဓိပ္ပာယ်မပျက်အောင် ပြန်ချုံ့ခိုင်းနေသည်..."
    )
    try:
        prompt = build_shorten_overlong_prompt(overlong)
        reply = await _send_prompt_and_get_reply(page, prompt, wait_for_upload=False)
        fixed_cnt = 0
        for row in reply.splitlines():
            m = re.match(r"^\s*(\d+)\s*[|:\.)]\s*(.+)$", row.strip())
            if not m:
                continue
            r_idx = int(m.group(1))
            if r_idx not in line_by_idx:
                continue
            _, _, _, _, new_emo, _, new_txt = extract_voice_tag(m.group(2).strip())
            if new_txt and burmese_spoken_char_len(new_txt) < burmese_spoken_char_len(
                line_by_idx[r_idx].burmese_text
            ):
                line_by_idx[r_idx].burmese_text = new_txt
                if new_emo and not line_by_idx[r_idx].emotion_tag:
                    line_by_idx[r_idx].emotion_tag = new_emo
                fixed_cnt += 1
        print(f"  -> [Timing-Fit Done] {fixed_cnt}/{len(overlong)} ကြောင်း ပြန်ချုံ့ပြီးပါပြီ!")
    except Exception as e:
        print(f"  -> [Timing-Fit Warn] 2nd pass skipped: {e}")

    return chunk_lines

async def _wait_for_gemini_ready(page, timeout_sec: float = 22.0) -> None:
    """Waits cleanly for Gemini Web prompt box to render on a fresh Guest page (auto-dismissing popups)."""
    waited = 0.0
    step = 0.8
    while waited < timeout_sec:
        await _dismiss_guest_signin_popup(page)
        try:
            await _find_prompt_box(page)
            return
        except Exception:
            await asyncio.sleep(step)
            waited += step

    print(
        "\n  [Action Required] Browser ထဲမှာ Gemini Chat Box ပွင့်လာရင် Enter နှိပ်ပါ..."
    )
    input("  Press Enter when Gemini chat is ready...")


async def _launch_fresh_guest_browser(p, hw: HardwareProfile):
    """Launches a clean non-persistent browser instance for Fresh Guest sessions."""
    base_kwargs = {
        "headless": False,
        "ignore_default_args": ["--enable-automation", "--no-sandbox"],
        "args": [
            "--start-maximized",
            "--disable-blink-features=AutomationControlled",
        ],
    }
    if hw.use_real_chrome:
        try:
            return await p.chromium.launch(channel="chrome", **base_kwargs)
        except Exception as e:
            print(f"  -> [Browser Fallback] System Chrome launch failed ({e}), using Playwright Chromium...")
    return await p.chromium.launch(**base_kwargs)


async def _open_fresh_guest_context_and_page(browser, label: str = ""):
    """Creates a brand-new isolated Guest context (zero cookies, zero history, zero saved login)."""
    tag = f" ({label})" if label else ""
    print(f"  -> [Fresh Guest] ဗီဒီယိုအသစ်အတွက် Gemini Guest အသစ်စက်စက် ဖွင့်နေပါသည်{tag}...")
    context = await browser.new_context(no_viewport=True)
    page = await context.new_page()
    await page.goto(cfg.GEMINI_URL, wait_until="domcontentloaded")
    await asyncio.sleep(1.5)
    await _wait_for_gemini_ready(page, timeout_sec=22.0)
    await _ensure_pro_model(page)
    return context, page


class GeminiVideoSession:
    """
    Holds ONE Fresh Guest Gemini chat for an ENTIRE video/episode (both Short and Long videos).
    - Lazy-opens only when Gemini translation is actually needed (skipped if cached).
    - All chunks within the same video stay inside this SAME chat so Gemini remembers the full plot,
      character names, pronouns, and story continuity!
    - Closes cleanly at the end of the video so the NEXT video starts with a brand-new Fresh Guest.
    """

    def __init__(self, hw: HardwareProfile, label: str = "Video") -> None:
        self.hw = hw
        self.label = label
        self._pw_cm = None
        self._pw = None
        self._browser = None
        self._context = None
        self._page = None
        self._is_persistent = False

    async def get_page(self, force_new_guest: bool = False):
        if self._pw is None:
            self._pw_cm = async_playwright()
            self._pw = await self._pw_cm.__aenter__()

        if cfg.GEMINI_FRESH_GUEST_SESSION:
            if self._browser is None:
                self._browser = await _launch_fresh_guest_browser(self._pw, self.hw)

            page_alive = False
            if self._page is not None and not force_new_guest:
                try:
                    page_alive = not self._page.is_closed()
                except Exception:
                    page_alive = False

            if not page_alive:
                if self._context is not None:
                    try:
                        await self._context.close()
                    except Exception:
                        pass
                    self._context = None
                    self._page = None
                self._context, self._page = await _open_fresh_guest_context_and_page(
                    self._browser, self.label
                )
            return self._page

        # Persistent profile mode (when gemini_fresh_guest_session == false)
        self._is_persistent = True
        page_alive = False
        if self._page is not None:
            try:
                page_alive = not self._page.is_closed()
            except Exception:
                page_alive = False

        if not page_alive:
            cfg.USER_DATA_DIR.mkdir(exist_ok=True)
            launch_kwargs = {
                "user_data_dir": str(cfg.USER_DATA_DIR.resolve()),
                "headless": False,
                "ignore_default_args": ["--enable-automation", "--no-sandbox"],
                "args": ["--start-maximized"],
            }
            if self.hw.use_real_chrome:
                launch_kwargs["channel"] = "chrome"
            self._context = await self._pw.chromium.launch_persistent_context(**launch_kwargs)
            self._page = (
                self._context.pages[0]
                if self._context.pages
                else await self._context.new_page()
            )
            await self._page.goto(cfg.GEMINI_URL, wait_until="domcontentloaded")
            await asyncio.sleep(1.5)
            await _wait_for_gemini_ready(self._page, timeout_sec=20.0)
            await _ensure_pro_model(self._page)
        return self._page

    async def close(self) -> None:
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                pass
            self._context = None
            self._page = None
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._pw_cm is not None:
            try:
                await self._pw_cm.__aexit__(None, None, None)
            except Exception:
                pass
            self._pw_cm = None
            self._pw = None


async def translate_zh_segments_via_gemini_web(
    zh_segments: list[dict],
    hw: HardwareProfile,
    session: Optional[GeminiVideoSession] = None,
    initial_context_lines: Optional[list[DialogueLine]] = None,
) -> list[DialogueLine]:
    chunks = [
        zh_segments[i : i + cfg.GEMINI_TRANSLATE_CHUNK_SIZE]
        for i in range(0, len(zh_segments), cfg.GEMINI_TRANSLATE_CHUNK_SIZE)
    ]

    all_lines: list[DialogueLine] = []
    prior_ctx: list[DialogueLine] = list(initial_context_lines[-5:]) if initial_context_lines else []

    owns_session = session is None
    active_session = session if session is not None else GeminiVideoSession(hw, label="Episode")

    try:
        for c_idx, chunk in enumerate(chunks, start=1):
            next_after = chunks[c_idx][0] if c_idx < len(chunks) else None

            # Default: gemini_fresh_guest_per_chunk == False -> stay in the SAME Guest chat for the entire video!
            force_new = bool(cfg.GEMINI_FRESH_GUEST_SESSION and cfg.GEMINI_FRESH_GUEST_PER_CHUNK and c_idx > 1)
            page = await active_session.get_page(force_new_guest=force_new)

            print(
                f"  -> [Gemini Context Translation] တရုတ် SRT ဘာသာပြန်ခိုင်းနေသည် "
                f"(Chunk {c_idx}/{len(chunks)} | {len(chunk)} lines)..."
            )
            ctx_window = (prior_ctx + all_lines)[-5:] if (prior_ctx or all_lines) else None
            prompt = build_zh_srt_translation_prompt(
                chunk,
                next_after_chunk=next_after,
                prev_context_lines=ctx_window,
            )
            # Chunk-level survival: a glitch/refusal reply or a parse
            # failure no longer kills the whole video. Wait, open a
            # FRESH chat and resend the chunk (up to 3 attempts).
            chunk_lines = None
            last_err: Optional[Exception] = None
            for attempt in range(1, 4):
                try:
                    raw_reply = await _send_prompt_and_get_reply(
                        page, prompt, wait_for_upload=False
                    )
                    if _is_gemini_refusal_reply(raw_reply) or _is_scene_missing_reply(raw_reply):
                        raise RuntimeError(f"Gemini glitch/refusal reply: {raw_reply[:60]!r}")
                    chunk_lines = parse_translated_chunk_locked_to_asr(raw_reply, chunk)
                    break
                except Exception as e:
                    last_err = e
                    if attempt >= 3:
                        raise
                    print(
                        f"  -> [Gemini Chunk Retry] Chunk {c_idx} attempt {attempt}/3 failed ({e}). "
                        f"Waiting 45s, opening a FRESH chat and resending..."
                    )
                    await asyncio.sleep(45)
                    try:
                        await page.goto(cfg.GEMINI_URL, wait_until="domcontentloaded")
                        await asyncio.sleep(1.5)
                        await _wait_for_gemini_ready(page, timeout_sec=20.0)
                    except Exception:
                        pass
            if chunk_lines is None:
                raise RuntimeError(f"Chunk {c_idx} failed: {last_err}")
            chunk_lines = await _auto_shorten_overlong_chunk(
                page, chunk_lines, chunk, next_after
            )
            print(
                f"  -> Chunk {c_idx}/{len(chunks)} Done! ({len(chunk_lines)} lines ready)"
            )
            all_lines.extend(chunk_lines)

        return sorted(all_lines, key=lambda x: x.start_sec)
    finally:
        if owns_session:
            await active_session.close()


async def fetch_script_via_gemini_web(
    small_video_path: Path,
    hw: HardwareProfile,
    session: Optional[GeminiVideoSession] = None,
) -> list[DialogueLine]:
    owns_session = session is None
    active_session = session if session is not None else GeminiVideoSession(hw, label="Video")
    try:
        page = await active_session.get_page(force_new_guest=False)
        await _upload_video_to_gemini_web(page, small_video_path)
        raw_reply = await _send_prompt_and_get_reply(
            page, cfg.GEMINI_WEB_PROMPT, wait_for_upload=True
        )
        lines = parse_web_reply_to_lines(raw_reply)
        print(f"  -> Got {len(lines)} lines from Gemini Web!")
        return lines
    finally:
        if owns_session:
            await active_session.close()
