import json
import re
import uuid
import threading
import time

from utilities.color_logger import ColoreLog
from utilities.logger import log, log_benchmark_row
from utilities.stats import get_linux_sysfs
from stream.helper_stream import HelperStream
from tools import execute_tool
from queue import Queue, Empty
from typing import Generator
from rich.console import Console

class ToolStreamGenerator(ColoreLog, HelperStream):
    # Gestisce il ciclo di chiamate tool e streaming finale
    def tool_stream_generator(self, message: list, prompt: str, max_new_tokens: int, use_client_tool: bool, disconnect_event: None):
        """
        Gestisce il ciclo completo di tool calling:
        1. Genera l'output completo (senza streaming).
        2. Se contiene <tool_call>: esegue il tool, reinserisce il risultato e rigenera.
        3. Alla fine, invia la risposta pulita in streaming al client.

        Supporta fino a 3 chiamate tool consecutive prima di forzare la risposta finale.

        Args:
            messages:       Lista messaggi OpenAI-format (per ricostruire il prompt).
            prompt:         Prompt iniziale già formattato con gli schemi tool.
            max_new_tokens: Limite token per ogni generazione.
        """
        lock_acquired = self.model_lock.acquire(timeout=120)
        response_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"

        if not lock_acquired:
            error_payload = {
                "error": {
                    "message": "GPU busy, blocked",
                    "type": "server_error",
                    "code": "gpu_busy"
                }
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
            return

        try:
            role_chunk = {
                        "id": response_id,
                        "model": self.model_name,
                        "choices": [
                            {
                                "delta": {
                                    "role": "assistant",
                                },
                                "index": 0
                            }
                        ]
                    }
            yield f"data: {json.dumps(role_chunk)}\n\n"

            current_message = list(message)
            current_prompt = prompt
            MAX_TOOL_CALLS = 6

            for attempt in range (MAX_TOOL_CALLS + 1):
                if disconnect_event is not None and disconnect_event.is_set():
                    print(f"{ColoreLog.ERRORE}[ERROR]{ColoreLog.RESET}Client disconnesso")
                    log.error("Client disconnesso")
                    return

                print(f"{ColoreLog.INFO}[TOOL_STREAM]{ColoreLog.RESET}Tentativo {attempt + 1}/{MAX_TOOL_CALLS} — Generazione in corso...")
                raw_output = yield from self._collect_generation(current_prompt, max_new_tokens, is_chat=True, disconnect_event=disconnect_event, response_id=response_id)
                if disconnect_event is not None and disconnect_event.is_set():
                    return
                log.debug(f"Raw output ({len(raw_output)} chars): {repr(raw_output)}")

                clean_output = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()

                tool_match = re.search(r"<tool_call>(.*?)</tool_call>", clean_output, flags=re.DOTALL)

                if tool_match and attempt < MAX_TOOL_CALLS:
                    tool_match_str = tool_match.group(1).strip()
                    log.debug(f"Tool call rilevata: {repr(tool_match_str)}")

                    try:
                        func_match = re.search(r"<function=([^>]+)", tool_match_str)
                        func_name = func_match.group(1) if func_match else None
                        if not func_name:
                            raise ValueError(f"Tool call name non rilevato: {tool_match_str[:200]}")

                        param_pattern = re.compile(r"<parameter=([^>]+)>\n(.*?)\n</parameter>", re.DOTALL)
                        arguments = {}
                        for match in param_pattern.finditer(tool_match_str):
                            param_name = match.group(1).strip()
                            param_value = match.group(2).strip()
                            arguments[param_name] = param_value

                        if use_client_tool:
                            call_id = f"call-{uuid.uuid4().hex[:20]}"
                            print(f"{ColoreLog.INFO}[TOOL_STREAM]{ColoreLog.RESET}Inoltro tool_call al client")
                            log.debug(f"Inoltro tool_call al client: {func_name} ({arguments})")

                            tool_call_chunk = {
                                "id": response_id,
                                "model": self.model_name,
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": call_id,
                                            "type": "function",
                                            "function": {
                                                "name": func_name,
                                                "arguments": json.dumps(arguments)
                                            }
                                        }]
                                    },
                                    "index": 0,
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(tool_call_chunk)}\n\n"

                            finish_chunk = {
                                "id": response_id,
                                "model": self.model_name,
                                "choices": [{
                                    "delta": {},
                                    "index": 0,
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": {
                                    "prompt_tokens": len(self.tokenizer.encode(current_prompt)),
                                    "completion_tokens": len(self.tokenizer.encode(raw_output)),
                                    "prompt_tokens_details": {
                                        "cached_tokens": 0
                                    },
                                    "cost": 0
                                }
                            }
                            yield f"data: {json.dumps(finish_chunk)}\n\n"
                            return

                        print(f"{ColoreLog.INFO}[TOOL]{ColoreLog.RESET}Chiamata {func_name}")
                        log.debug(f"Chiamata {func_name} ({arguments})")
                        result = execute_tool(func_name, arguments)
                        print(f"{ColoreLog.SUCCESS}[TOOL]{ColoreLog.RESET}Risultato: success")
                        log.debug(f"Risultato: {result}")

                        current_message.append({"role": "assistant", "content": raw_output})
                        current_message.append({"role": "tool", "content": result, "name": func_name})

                        current_prompt = self.tokenizer.apply_chat_template(
                            current_message,
                            tokenize=False,
                            add_generation_prompt=True
                        )
                        continue

                    except (json.JSONDecodeError, Exception) as e:
                        print(f"{ColoreLog.ERRORE}[ERROR]{ColoreLog.RESET}Errore parsing tool call")
                        log.error(f"Error: {e}")

                usage = {
                    "prompt_tokens": len(self.tokenizer.encode(current_prompt)),
                    "completion_tokens": len(self.tokenizer.encode(raw_output)),
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "cost": 0,
                }
                final_chunk = {
                    "id": response_id,
                    "model": self.model_name,
                    "choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
                    "usage": usage,
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                break

        finally:
            self.model_lock.release()

    # Esegue generazione non-streaming del modello
    def _collect_generation(self, prompt: str, max_new_tokens: int, is_chat: bool, disconnect_event=None, response_id=None) -> Generator[str, None, str]:
        """
        Esegue la generazione e restituisce l'output completo come stringa.
        Presuppone che il lock sia già acquisito dal chiamante.

        Args:
            prompt:         Prompt già formattato da apply_chat_template.
            max_new_tokens: Limite token da generare.
            is_chat:        True per chat (sampling), False per completions (greedy).

        Returns:
            Output grezzo completo del modello (incluso eventuale blocco <think>).
        """

        token_queue = Queue()
        stop_event = threading.Event()

        def ov_streamer(subword: str) -> bool:
            if stop_event.is_set() or (disconnect_event is not None and disconnect_event.is_set()):
                return True
            token_queue.put(subword)
            return False

        def run_generation():
            try:
                config = self._build_generation_config(max_new_tokens, is_chat)
                self.pipe.generate(prompt, generation_config=config, streamer=ov_streamer)
            except Exception as e:
                print(f"{ColoreLog.ERRORE}[ERROR]{ColoreLog.RESET}Errore generazione")
                log.error(f"Error: {e}")
            finally:
                token_queue.put(None)

        thread = threading.Thread(target=run_generation)
        thread.start()

        output = ""
        think_buffer = ""
        in_answer = False
        pending = ""
        tool_mode = False
        start_time = time.time()
        gen_start = None
        started = False
        ttlt_think = 0
        token_count_think = 0

        try:
            console = Console()

            console.print("Pensiero:", style="bold dim cyan")

            last_sent_hb = time.monotonic()
            HEARTBEAT = 15

            while True:
                try:
                    now = time.monotonic()
                    if now - last_sent_hb >= HEARTBEAT:
                        yield ": heartbeat\n\n"
                        last_sent_hb = now
                        continue

                    token = token_queue.get(timeout=15.0)

                except Empty:
                    continue

                if token is None:
                    if gen_start is None:
                        gen_start = start_time

                    response_time = time.time() - gen_start
                    token_count_risposta = len(self.tokenizer.encode(output))
                    rate = token_count_risposta / response_time if response_time > 0 else 0
                    print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET}Generazione completata in {response_time:.2f} secondi. Rate: {rate:.2f} token/s. Token generati: {token_count_risposta}\n")
                    break

                if not in_answer:
                    console.print(token, end="", style="dim cyan", markup=False)
                    think_buffer += token

                    if "</think>" not in think_buffer:
                        continue

                    in_answer = True
                    gen_start = time.time()
                    think_text = think_buffer.split("</think>", 1)[0]
                    token = think_buffer.split("</think>", 1)[-1]

                    token_count_think = len(self.tokenizer.encode(think_text))
                    ttlt_think = gen_start - start_time
                    print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET}Pensiero completato in {ttlt_think:.2f} secondi. Rate: {token_count_think / max(ttlt_think, 0.001):.1f} token/s. Token generati: {token_count_think}.")

                    if not token:
                        continue

                output += token

                if tool_mode or response_id is None:
                    continue
                if "<|" in token or "|>" in token:
                    continue

                pending += token

                if not started:
                    pending = pending.lstrip()
                    if not pending:
                        continue
                    started = True

                safe, pending, tool_mode = self._split_safe(pending)
                if safe:
                    yield self._sse_delta(response_id, safe)
        finally:
            stop_event.set()
            thread.join()


        stats = get_linux_sysfs()

        log_benchmark_row([
            self.model_name,
            len(self.tokenizer.encode(prompt)),
            self.mtp_enabled,
            round(ttlt_think, 2),
            token_count_think,
            round(token_count_think/max(ttlt_think, 0.001), 1),
            round(response_time, 2),
            token_count_risposta,
            round(rate, 2),
            stats["card1"]["vram_used_mb"],
            stats["card1"]["temp_c"],
            stats["card2"]["vram_used_mb"],
            stats["card2"]["temp_c"]
        ])

        return output
