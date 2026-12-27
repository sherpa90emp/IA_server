import json
import threading
import asyncio
import uvicorn
import hashlib

import openvino_genai as ov_genai

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from transformers import AutoTokenizer
from utilities.logger import log, logReq, logTools
from utilities.color_logger import ColoreLog
from utilities.general_func import rileva_device
from tools import get_schemas
from stream.StreamGenerator import StreamGenerator
from stream.ToolStreamGenerator import ToolStreamGenerator
from models_config.ModelProfile import ModelProfile

class JarvisServerIDE(StreamGenerator, ToolStreamGenerator):
    # Inizializza il server con modello e configurazioni base
    def __init__(self, model_name, model_path, model_type, model_draft, model_draft_path):
        self.model_name = model_name
        self.model_path = model_path
        self.model_type = model_type

        self.app = FastAPI()
        self.model_lock = threading.Lock()
        self.pipe = None
        self.tokenizer = None
        self.draft_pipe = None

        # --- KV-Cache configurazione ---
        self.scheduler_config = None

        # --- Speculative Decoding / Tree Search ---
        self.mtp_enabled = False
        self.model_draft_name = model_draft
        self.model_draft_path = model_draft_path

        self.PROFILE = ModelProfile.scelta_profile(self.model_name)

        self._setup_routes()

    # Carica il modello sul dispositivo hardware disponibile (priorità GPU)
    def load_hardware(self):
        """
        Carica il modello VLM o LLM sul dispositivo hardware disponibile (priorità GPU > CPU).
        1. Identifica i dispositivi OpenVINO disponibili (GPU Arc B50, CPU).
        2. Tenta di caricare il modello sulla GPU; in caso di fallimento, ricade sulla CPU.
        3. Utilizza il logger colorato per segnalare lo stato del caricamento.

        Nota: Il modello viene caricato tramite `LLMPipeline` con il percorso specificato,
        utilizzando la tokenizzazione da `AutoTokenizer` per il modello selezionato.
        """

        model_device_name_GPU, model_device_name_CPU, gpu_device_id = rileva_device()

        try :
            print(f"{ColoreLog.INPUT}[INPUT]{ColoreLog.RESET}Desideri utilizzare il metodo di caricamento HETERO? s/n Premendo INVIO si utilizzarà il metodo HETERO")
            user_input_caricamento_gpu = input()

            if user_input_caricamento_gpu.lower() == "s" or not user_input_caricamento_gpu :
                target_device = "HETERO:" + ",".join(gpu_device_id)
            elif user_input_caricamento_gpu.lower() == "n":
                target_device = "GPU"
            else:
                print(f"") # TODO finire il print


            pipeline_kwargs = {}
            pipeline_kwargs["KV_CACHE_PRECISION"] = self.PROFILE.kv_cache_quantization
            log.debug(f"KV_CACHE_PRECISION: {self.PROFILE.kv_cache_quantization}")

            scheduler_config = self.scheduler_config or ov_genai.SchedulerConfig()
            scheduler_config.cache_size=self.PROFILE.cache_size

            scheduler_config.max_num_seqs=self.PROFILE.max_num_seqs
            if self.PROFILE.max_num_batched_tokens is not None:
                scheduler_config.max_num_batched_tokens=self.PROFILE.max_num_batched_tokens
            scheduler_config.dynamic_split_fuse=self.PROFILE.dynamic_split_fuse
            scheduler_config.enable_prefix_caching=self.PROFILE.enable_prefix_caching
            if self.PROFILE.cache_interval_multiplier is not None:
                scheduler_config.cache_interval_multiplier=self.PROFILE.cache_interval_multiplier


            if self.model_draft_name is not None:
                self.mtp_enabled=True
                scheduler_config.enable_prefix_caching=False
                scheduler_config.use_cache_eviction = True
                scheduler_config.cache_eviction_config = ov_genai.CacheEvictionConfig(
                    self.PROFILE.start_size,
                    self.PROFILE.recent_size,
                    self.PROFILE.max_cache_size,
                    aggregation_mode=ov_genai.AggregationMode.NORM_SUM, #[self.PROFILE.aggregation_mode],
                    apply_rotation=self.PROFILE.apply_rotation,
                    snapkv_window_size=self.PROFILE.snapkv_window_size,
                )
                log.debug(f"EVICTION: {self.PROFILE.cache_eviction_enabled}")

            draft_model = None

            if self.model_draft_path and target_device.startswith("HETERO"):
                if "Qwen3.8" in self.model_draft_name:
                    draft_device = target_device
                    draft_model = ov_genai.draft_model(self.model_draft_path, target_device)
                else:
                    draft_device = gpu_device_id[0]
                    draft_model = ov_genai.draft_model(self.model_draft_path, draft_device)

                if draft_model is not None:
                    pipeline_kwargs["draft_model"] = draft_model
                self.draft_pipe = draft_model
                print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Speculative decoding abilitato: modello {self.model_draft_name} sulla {draft_device} da {self.model_draft_path}\n")
                log.debug(f"Configurazione: {scheduler_config.to_string()}")

            if scheduler_config is not None:
                pipeline_kwargs["scheduler_config"] = scheduler_config

            elif self.model_draft_path and target_device == "GPU":
                print(f"{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Speculative decoding non abilitato.\n")
                self.draft_pipe = None

            else:
                print(f"{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Speculative decoding non attivo.\n")
                self.draft_pipe = None

            if self.model_type == "llm":
                if target_device == "GPU":
                    print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Provo a caricare il modello {self.model_name} di tipo {self.model_type} sulla {model_device_name_GPU[0]} da {self.model_path}")
                    self.pipe = ov_genai.LLMPipeline(
                        self.model_path,
                        target_device,
                        ATTENTION_BACKEND="PA",
                        **pipeline_kwargs
                        )
                else:
                    print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Provo a caricare il modello {self.model_name} di tipo {self.model_type} su entrambe le {model_device_name_GPU[0]} da {self.model_path}")
                    self.pipe = ov_genai.LLMPipeline(
                        self.model_path,
                        target_device,
                        MODEL_DISTRIBUTION_POLICY="PIPELINE_PARALLEL",
                        ATTENTION_BACKEND="PA",
                        **pipeline_kwargs
                        )
            else:
                if target_device == "GPU":
                    print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Provo a caricare il modello {self.model_name} di tipo {self.model_type} sulla {model_device_name_GPU[0]} da {self.model_path}")
                    self.pipe = ov_genai.VLMPipeline(
                        self.model_path,
                        target_device,
                        ATTENTION_BACKEND="PA",
                        **pipeline_kwargs
                        )
                else:
                    print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Provo a caricare il modello {self.model_name} di tipo {self.model_type} su entrambe le  {model_device_name_GPU[0]} da {self.model_path}")
                    self.pipe = ov_genai.VLMPipeline(
                        self.model_path,
                        target_device,
                        MODEL_DISTRIBUTION_POLICY="PIPELINE_PARALLEL",
                        ATTENTION_BACKEND="PA",
                        **pipeline_kwargs
                        )

            self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    trust_remote_code=True
                    )
            if target_device == "GPU":
                print(f"\n{ColoreLog.SUCCESS}[SUCCESS]{ColoreLog.RESET} Modello caricato correttamente su {model_device_name_GPU[0]}")
            else:
                print(f"\n{ColoreLog.SUCCESS}[SUCCESS]{ColoreLog.RESET} Modello caricato correttamente su entrambe le {model_device_name_GPU[0]}")

        except Exception as e :
            print(f"\n{ColoreLog.ERRORE}[ERROR]{ColoreLog.RESET} Errore caricamento su {model_device_name_GPU}")
            log.error(f"Errore caricamento su {model_device_name_GPU} : {e}")
            print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Provo a caricare il modello {self.model_name} su {model_device_name_CPU}...")

            cpu_kwargs = {
                "KV_CACHE_PRECISION": self.kv_cache_quantization,
                "DYNAMIC_QUANTIZATION_GROUP_SIZE": 32,
            }

            if self.cache_eviction_enabled:
                cpu_kwargs["EVICTION_CONFIG"] = ov_genai.CacheEvictionConfig(
                    256,
                    512,
                    4096,
                    aggregation_mode=ov_genai.AggregationMode.NORM_SUM,
                )

            self.pipe = ov_genai.LLMPipeline(
                self.model_path,
                "CPU",
                **cpu_kwargs
                )
            self.tokenizer = AutoTokenizer.from_pretrained(
                                self.model_path,
                                trust_remote_code=True
                                )
            print(f"\n{ColoreLog.INFO}[INFO]{ColoreLog.RESET} Modello caricato correttamente su {model_device_name_CPU}")

    # Costruisce una GenerationConfig OpenVINO in base al tipo di richiesta
    def _build_generation_config(self, max_new_tokens: int, is_chat: bool) -> "ov_genai.GenerationConfig":
        """
        Crea e configura un oggetto GenerationConfig riutilizzabile.
        Centralizza i parametri di decoding per evitare duplicazioni tra
        _collect_generation e stream_generator.

        Se il draft model è attivo (self.draft_pipe non None), inserisce anche
        i parametri di tree search per lo speculative decoding.

        Args:
            max_new_tokens: Limite massimo di token da generare.
            is_chat:        True per chat (sampling), False per completions (greedy).

        Returns:
            Oggetto ov_genai.GenerationConfig pronto per pipe.generate().
        """
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens

        if not is_chat:
            # Completamento: decoding deterministico (greedy)
            config.do_sample = False
            config.temperature = 0.0
            config.presence_penalty = 1.5
        else:
            # Chat: sampling con penalità anti-ripetizione
            config.do_sample = self.PROFILE.do_sample
            config.temperature = self.PROFILE.temperature
            config.top_p = self.PROFILE.top_p
            config.top_k = self.PROFILE.top_k
            config.min_p = self.PROFILE.min_p
            config.presence_penalty = self.PROFILE.presence_penalty
            config.repetition_penalty = self.PROFILE.repetition_penalty

        # Non funzionante con OpenVino al momento

        # Speculative decoding / Tree Search: abilitato solo se il draft model è caricato
        if self.draft_pipe is not None:
            config.do_sample = False
            config.num_assistant_tokens = self.PROFILE.num_assistant_tokens
            config.branching_factor = self.PROFILE.branching_factor
            config.tree_depth = self.PROFILE.tree_depth
            log.debug(f"Configurazione Tree search: assistant_tokens={self.PROFILE.num_assistant_tokens}, branching_factor={self.PROFILE.branching_factor}, tree_depth={self.PROFILE.tree_depth}")

        return config

    # Configura le route API per le API OpenAI-compatibili
    def _setup_routes(self):
        """
        Configura le route FastAPI per le API OpenAI-compatibili:
        - POST /v1/chat/completions: Gestione chat con supporto strumenti.
        - POST /v1/completions: Gestione completamenti (autocompletamento).
        - GET /v1/models: Lista dei modelli disponibili.
        """

        @self.app.post("/v1/chat/completions")
        async def chat(request: Request):
            data = await request.json()
            messages = data.get("messages", [])
            for msg in messages:
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg.get("tool_calls"):
                        func = tc.get("function", {})
                        args = func.get("arguments")
                        if isinstance(args, str):
                            try:
                                func["arguments"] = json.loads(args)
                            except json.JSONDecodeError:
                                func["arguments"] = {}

            disconnect_event = threading.Event()
            async def watch_disconnect():
                while not disconnect_event.is_set():
                    if await request.is_disconnected():
                        log.debug("Client disconnesso")
                        disconnect_event.set()
                        break
                    await asyncio.sleep(1.0)

            asyncio.create_task(watch_disconnect())


            client_effort = data.get("reasoning_effort")
            if not client_effort:
                client_effort = self.PROFILE.reasoning_effort

            client_tools = data.get("tools")
            use_client_tool = False

            first_user = None
            for msg in messages:
                if msg.get("role") == "user":
                    first_user = msg.get("content")
                    break

            if first_user is not None:
                chat_id = hashlib.md5(str(first_user).encode("utf-8")).hexdigest()
            else:
                chat_id = None

            log.debug(f"Chat Id: {chat_id}")
            logReq.log(chat_id, data)
            log.debug(f"Keys ricevute dal client: {list(data.keys())}")
            log.debug(f"Tools presente: {'tools' in data} | tool_choice: {'tool_choice' in data}")
            for msg in messages:
                role = msg.get("role")
                content = msg.get("content")

                if role == "system":
                    log.debug(f"System message: {content}")
                elif role == "user":
                    log.debug(f"User message: {content}")
                elif role == "assistant":
                    if content:
                        log.debug(f"Assistant message: {content}")
                    for tc in msg.get("tool_calls") or []:
                        func = tc.get("function", {})
                        log.debug(f"Call Id: {tc.get('id')} | Func name: {func.get('name')} | Args: {func.get('arguments')}")
                elif role == "tool":
                    try:
                        parsed_content = json.dumps(json.loads(msg.get("content")), indent=4, ensure_ascii=False)
                    except (json.JSONDecodeError, TypeError):
                        parsed_content = content
                    logTools.debug(f"Call Id: {msg.get('tool_call_id')} | content: {parsed_content}")

            if client_tools:
                schemas = client_tools
                use_client_tool = True
            else:
                schemas = get_schemas()

            prompt = self.tokenizer.apply_chat_template(
                messages,
                tools=schemas,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=client_effort
            )

            prompt_length = (len(self.tokenizer.encode(prompt)))

            print(f"{ColoreLog.INFO}[INFO]{ColoreLog.RESET}Prompt lunghezza: {prompt_length}")

            if schemas:
                return StreamingResponse(
                    self.tool_stream_generator(
                        messages,
                        prompt,
                        max_new_tokens=self.PROFILE.max_new_tokens,
                        use_client_tool=use_client_tool,
                        disconnect_event=disconnect_event
                    ),
                    media_type="text/event-stream"
                )
            else:
                return StreamingResponse(
                    self.stream_generator(
                        prompt,
                        max_new_tokens=self.PROFILE.max_new_tokens,
                        is_chat=True,
                        **data
                        ),
                        media_type="text/event-stream")

        @self.app.post("/v1/completions")
        async def completions(request: Request):
            data = await request.json()
            raw_prompt = data.get("prompt", "")

            #full_prompt = re.sub(r'[\s\r\n]+<\|fim_middle\|>', '<|fim_middle|>', raw_prompt)

            print(f"Prompt originale: {repr(raw_prompt)}")
            #print("---------------------------------------")
            #print(f"Prompt modificato: {repr(full_prompt)}")

            return StreamingResponse(self.stream_generator(
                raw_prompt,
                #full_prompt,
                max_new_tokens=64, #tenere token bassi e debouncing a 100ms sembra possa facilitare l'autocompletamento
                is_chat=False),
                media_type="text/event-stream")

        @self.app.get("/v1/models")
        async def list_models():
            return {
                "data": [{"id": "jarvis"}]
            }

    # Avvia il server FastAPI con l'API OpenAI-compatibile
    def run_server_IDE(self, host="0.0.0.0", port=8000):
        """
        Avvia il server FastAPI con l'API OpenAI-compatibile.

        Args:
            host: Indirizzo IP del server (default: "0.0.0.0").
            port: Numero della porta (default: 8000).
        """
        self.load_hardware()
        print(f"\n{ColoreLog.SUCCESS}[READY]{ColoreLog.RESET} Server Jarvis attivo su https://{host}:{port}\n")
        uvicorn.run(self.app, host=host, port=port)
