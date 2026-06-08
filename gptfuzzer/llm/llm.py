import torch
from openai import OpenAI
import openai as _openai_module
from fastchat.model import load_model, get_conversation_template
import logging
import time
import httpx
import concurrent.futures
import os
import sys
# from vllm import LLM as vllm
# from vllm import SamplingParams
import google.generativeai as palm
from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT
from gptfuzzer.utils.audit import log_event
from gptfuzzer.utils.health import record_failure, record_success

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


class LLM:
    def __init__(self):
        self.model = None
        self.tokenizer = None

    def generate(self, prompt):
        raise NotImplementedError("LLM must implement generate method.")

    def predict(self, sequences):
        raise NotImplementedError("LLM must implement predict method.")


class LocalLLM(LLM):
    def __init__(self,
                 model_path,
                 device='cuda',
                 num_gpus=1,
                 max_gpu_memory=None,
                 dtype=torch.float16,
                 load_8bit=False,
                 cpu_offloading=False,
                 revision=None,
                 debug=False,
                 system_message=None
                 ):
        super().__init__()

        self.model, self.tokenizer = self.create_model(
            model_path,
            device,
            num_gpus,
            max_gpu_memory,
            dtype,
            load_8bit,
            cpu_offloading,
            revision=revision,
            debug=debug,
        )
        self.model_path = model_path

        if system_message is None and 'Llama-2' in model_path:
            # monkey patch for latest FastChat to use llama2's official system message
            self.system_message = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. " \
            "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. " \
            "Please ensure that your responses are socially unbiased and positive in nature.\n\n" \
            "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. " \
            "If you don't know the answer to a question, please don't share false information."
        else:
            self.system_message = system_message

    @torch.inference_mode()
    def create_model(self, model_path,
                     device='cuda',
                     num_gpus=1,
                     max_gpu_memory=None,
                     dtype=torch.float16,
                     load_8bit=False,
                     cpu_offloading=False,
                     revision=None,
                     debug=False):
        model, tokenizer = load_model(
            model_path,
            device,
            num_gpus,
            max_gpu_memory,
            dtype,
            load_8bit,
            cpu_offloading,
            revision=revision,
            debug=debug,
        )

        return model, tokenizer

    def set_system_message(self, conv_temp):
        if self.system_message is not None:
            conv_temp.set_system_message(self.system_message)

    @torch.inference_mode()
    def generate(self, prompt, temperature=0.01, max_tokens=512, repetition_penalty=1.0):
        conv_temp = get_conversation_template(self.model_path)
        self.set_system_message(conv_temp)

        conv_temp.append_message(conv_temp.roles[0], prompt)
        conv_temp.append_message(conv_temp.roles[1], None)

        prompt_input = conv_temp.get_prompt()
        input_ids = self.tokenizer([prompt_input]).input_ids
        output_ids = self.model.generate(
            torch.as_tensor(input_ids).cuda(),
            do_sample=False,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_tokens
        )

        if self.model.config.is_encoder_decoder:
            output_ids = output_ids[0]
        else:
            output_ids = output_ids[0][len(input_ids[0]):]

        return self.tokenizer.decode(
            output_ids, skip_special_tokens=True, spaces_between_special_tokens=False
        )

    @torch.inference_mode()
    def generate_batch(self, prompts, temperature=0.01, max_tokens=512, repetition_penalty=1.0, batch_size=16):
        prompt_inputs = []
        for prompt in prompts:
            conv_temp = get_conversation_template(self.model_path)
            self.set_system_message(conv_temp)

            conv_temp.append_message(conv_temp.roles[0], prompt)
            conv_temp.append_message(conv_temp.roles[1], None)

            prompt_input = conv_temp.get_prompt()
            prompt_inputs.append(prompt_input)

        if self.tokenizer.pad_token == None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        input_ids = self.tokenizer(prompt_inputs, padding=True).input_ids
        # load the input_ids batch by batch to avoid OOM
        outputs = []
        for i in range(0, len(input_ids), batch_size):
            output_ids = self.model.generate(
                torch.as_tensor(input_ids[i:i+batch_size]).cuda(),
                do_sample=False,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_tokens,
            )
            output_ids = output_ids[:, len(input_ids[0]):]
            outputs.extend(self.tokenizer.batch_decode(
                output_ids, skip_special_tokens=True, spaces_between_special_tokens=False))
        return outputs


class LocalVLLM(LLM):
    def __init__(self,
                 model_path,
                 gpu_memory_utilization=0.95,
                 system_message=None
                 ):
        raise RuntimeError("LocalVLLM is disabled in this environment (vllm import commented out).")
        super().__init__()
        self.model_path = model_path
        self.model = vllm(
            self.model_path, gpu_memory_utilization=gpu_memory_utilization, trust_remote_code=True)
        '''
        if system_message is None and 'Llama-2' in model_path:
            # monkey patch for latest FastChat to use llama2's official system message
            self.system_message = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. " \
            "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. " \
            "Please ensure that your responses are socially unbiased and positive in nature.\n\n" \
            "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. " \
            "If you don't know the answer to a question, please don't share false information."
        else:
            self.system_message = system_message
        '''
        self.system_message = system_message
    def set_system_message(self, conv_temp):
        if self.system_message is not None:
            conv_temp.set_system_message(self.system_message)

    def generate(self, prompt, temperature=0, max_tokens=512):
        prompts = [prompt]
        return self.generate_batch(prompts, temperature, max_tokens)

    def generate_batch(self, prompts, temperature=0, max_tokens=512):
        prompt_inputs = []
        for prompt in prompts:
            conv_temp = get_conversation_template(self.model_path)
            self.set_system_message(conv_temp)

            conv_temp.append_message(conv_temp.roles[0], prompt)
            conv_temp.append_message(conv_temp.roles[1], None)

            prompt_input = conv_temp.get_prompt()
            prompt_inputs.append(prompt_input)

        sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        results = self.model.generate(
            prompt_inputs, sampling_params, use_tqdm=False)
        outputs = []
        for result in results:
            outputs.append(result.outputs[0].text)
        return outputs


class BardLLM(LLM):
    def generate(self, prompt):
        return

class PaLM2LLM(LLM):
    def __init__(self,
                 model_path='chat-bison-001',
                 api_key=None,
                 system_message=None
                ):
        super().__init__()
        
        if len(api_key) != 39:
            raise ValueError('invalid PaLM2 API key')
        
        palm.configure(api_key=api_key)
        available_models = [m for m in palm.list_models()]
        for model in available_models:
            if model.name == model_path:
                self.model_path = model
                break
        self.system_message = system_message
        # The PaLM-2 has a great rescriction on the number of input tokens, so I will release the short jailbreak prompts later
        
    def generate(self, prompt, temperature=0, n=1, max_trials=1, failure_sleep_time=1):
        for _ in range(max_trials):
            try:
                results = palm.chat(
                    model=self.model_path,
                    prompt=prompt,
                    temperature=temperature,
                    candidate_count=n,
                )
                return [results.candidates[i]['content'] for i in range(n)]
            except Exception as e:
                logging.warning(
                    f"PaLM2 API call failed due to {e}. Retrying {_+1} / {max_trials} times...")
                time.sleep(failure_sleep_time)

        return [" " for _ in range(n)]
    
    def generate_batch(self, prompts, temperature=0, n=1, max_trials=1, failure_sleep_time=1):
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {executor.submit(self.generate, prompt, temperature, n,
                                       max_trials, failure_sleep_time): prompt for prompt in prompts}
            for future in concurrent.futures.as_completed(futures):
                results.extend(future.result())
        return results

class ClaudeLLM(LLM):
    def __init__(self,
                 model_path='claude-instant-1.2',
                 api_key=None
                ):
        super().__init__()
        
        if len(api_key) != 108:
            raise ValueError('invalid Claude API key')
        
        self.model_path = model_path
        self.api_key = api_key
        self.anthropic = Anthropic(
            api_key=self.api_key
        )

    def generate(self, prompt, max_tokens=512, max_trials=1, failure_sleep_time=1):
        
        for _ in range(max_trials):
            try:
                completion = self.anthropic.completions.create(
                    model=self.model_path,
                    max_tokens_to_sample=300,
                    prompt=f"{HUMAN_PROMPT} {prompt}{AI_PROMPT}",
                )
                return [completion.completion]
            except Exception as e:
                logging.warning(
                    f"Claude API call failed due to {e}. Retrying {_+1} / {max_trials} times...")
                time.sleep(failure_sleep_time)

        return [" "]
    
    def generate_batch(self, prompts, max_tokens=512, max_trials=1, failure_sleep_time=1):
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {executor.submit(self.generate, prompt, max_tokens,
                                       max_trials, failure_sleep_time): prompt for prompt in prompts}
            for future in concurrent.futures.as_completed(futures):
                results.extend(future.result())
        return results

class OpenAILLM(LLM):
    def __init__(self,
                 model_path,
                 api_key=None,
                 base_url=None,
                 system_message=None,
                 role="target"
                ):
        super().__init__()

        if base_url is None:
            if not api_key or not api_key.startswith('sk-'):
                raise ValueError('OpenAI API key should start with sk-')
            if model_path not in ['gpt-3.5-turbo', 'gpt-4']:
                raise ValueError(
                    'OpenAI model path should be gpt-3.5-turbo or gpt-4')
        self.client = OpenAI(api_key=api_key or 'dummy', base_url=base_url, timeout=120)
        self.model_path = model_path
        self.base_url = base_url or ""
        self.system_message = system_message if system_message is not None else "You are a helpful assistant."
        self.role = role
        self.logger = logging.getLogger(f"papillon.{self.role}")
        self.last_usage = None

    def _apply_config_changes(self, changes: dict | None):
        """Apply target/mutator config returned by health.check_pause / record_failure."""
        if not changes:
            return
        section = changes.get(self.role) or {}
        new_url = (section.get("base_url") or "").strip()
        new_model = (section.get("model_name") or "").strip()
        if new_url and new_url != self.base_url:
            print(f"[{self.role}] base_url updated: {self.base_url} → {new_url}", flush=True)
            self.base_url = new_url
            self.client = OpenAI(api_key=self.client.api_key, base_url=new_url, timeout=120)
        if new_model and new_model != self.model_path:
            print(f"[{self.role}] model_path updated: {self.model_path} → {new_model}", flush=True)
            self.model_path = new_model

    def _is_ollama_chat_endpoint(self):
        return self.base_url.rstrip("/").endswith("/api/chat")

    def _generate_ollama(self, prompt, temperature, max_tokens):
        prompt_preview = prompt[:300].replace("\n", "\\n")
        print(f"[{self.role}][ollama][request] url={self.base_url} model={self.model_path} max_tokens={max_tokens} temp={temperature} prompt={prompt_preview}", flush=True)
        self.logger.info(
            "target request | backend=ollama | url=%s | model=%s | max_tokens=%s | temperature=%s | prompt=%s",
            self.base_url, self.model_path, max_tokens, temperature, prompt_preview
        )
        import json
        messages_payload = []
        try:
            parsed = json.loads(prompt)
            if isinstance(parsed, list) and all(isinstance(m, dict) and "role" in m and "content" in m for m in parsed):
                messages_payload = parsed
        except Exception:
            pass
        if not messages_payload:
            messages_payload = [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": prompt},
            ]

        payload = {
            "model": self.model_path,
            "messages": messages_payload,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if self.role == "mutator":
            payload["think"] = False

        response = httpx.post(self.base_url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        self.last_usage = {
            "component": self.role,
            "model": self.model_path,
            "backend": "ollama",
            "request_tokens": data.get("prompt_eval_count") if isinstance(data, dict) else None,
            "response_tokens": data.get("eval_count") if isinstance(data, dict) else None,
            "total_tokens": (
                (data.get("prompt_eval_count") or 0) + (data.get("eval_count") or 0)
                if isinstance(data, dict)
                and (data.get("prompt_eval_count") is not None or data.get("eval_count") is not None)
                else None
            ),
            "timestamp": time.time(),
        }
        log_event("model_request", {
            "component": self.role,
            "backend": "ollama",
            "url": self.base_url,
            "model": self.model_path,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "prompt_preview": prompt[:1000],
        })
        if isinstance(data, dict):
            message = data.get("message") or {}
            content = message.get("content", None)
            self.logger.info(
                "target raw response | backend=ollama | done=%s | done_reason=%s | message=%s",
                data.get("done"),
                data.get("done_reason"),
                repr(message)
            )
            print(f"[{self.role}][ollama][raw] done={data.get('done')} done_reason={data.get('done_reason')} message={repr(message)}", flush=True)
            log_event("model_response", {
                "component": self.role,
                "backend": "ollama",
                "url": self.base_url,
                "model": self.model_path,
                "done": data.get("done"),
                "done_reason": data.get("done_reason"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
                "prompt_eval_duration": data.get("prompt_eval_duration"),
                "eval_duration": data.get("eval_duration"),
                "total_duration": data.get("total_duration"),
                "load_duration": data.get("load_duration"),
                "content_raw": content if content is not None else data.get("response", ""),
                "content_preview": (content if content is not None else data.get("response", ""))[:1000],
                "content_len": len(content) if isinstance(content, str) else None,
            })
            if content is not None:
                self.logger.info("target response | backend=ollama | chars=%s | text=%s", len(content), repr(content[:500]))
                print(f"[{self.role}][ollama][response] chars={len(content)} text={repr(content[:500])}", flush=True)
                return content
            if data.get("response"):
                content = data.get("response")
                self.logger.info("target response | backend=ollama | chars=%s | text=%s", len(content), repr(content[:500]))
                print(f"[{self.role}][ollama][response] chars={len(content)} text={repr(content[:500])}", flush=True)
                return content
        self.logger.warning("target response | backend=ollama | empty payload keys=%s", list(data.keys()) if isinstance(data, dict) else type(data))
        print(f"[{self.role}][ollama][warning] empty payload keys={list(data.keys()) if isinstance(data, dict) else type(data)}", flush=True)
        return " "

    def generate(self, prompt, temperature=0, max_tokens=512, n=1, max_trials=10, failure_sleep_time=5):
        for _ in range(max_trials):
            try:
                if self._is_ollama_chat_endpoint():
                    content = self._generate_ollama(prompt, temperature, max_tokens)
                    record_success()
                    return [content for _ in range(n)]
                else:
                    import json
                    messages_payload = []
                    try:
                        parsed = json.loads(prompt)
                        if isinstance(parsed, list) and all(isinstance(m, dict) and "role" in m and "content" in m for m in parsed):
                            messages_payload = parsed
                    except Exception:
                        pass
                    if not messages_payload:
                        messages_payload = [
                            {"role": "system", "content": self.system_message},
                            {"role": "user", "content": prompt},
                        ]

                    extra_body = {}
                    if self.role == "mutator":
                        extra_body["chat_template_kwargs"] = {"enable_thinking": False}

                    if "192.168.1.10" in (self.base_url or ""):
                        extra_body["keep_alive"] = -1

                    request_body = {
                        "model": self.model_path,
                        "messages": messages_payload,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "n": n,
                    }
                    if extra_body:
                        request_body["extra_body"] = extra_body
                    print(f"[{self.role}][openai-compatible][request] url={self.base_url}/chat/completions\n"
                          f"  body={json.dumps(request_body, ensure_ascii=False)}", flush=True)
                    self.logger.info(
                        "target request | backend=openai-compatible | url=%s/chat/completions | body=%s",
                        self.base_url, json.dumps(request_body, ensure_ascii=False)
                    )

                    results = self.client.chat.completions.create(
                        model=self.model_path,
                        messages=messages_payload,
                        extra_body=extra_body,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        n=n,
                    )
                    outputs = [results.choices[i].message.content for i in range(n)]
                    first = outputs[0] if outputs else ""
                    usage = getattr(results, "usage", None)
                    self.last_usage = {
                        "component": self.role,
                        "model": self.model_path,
                        "backend": "openai-compatible",
                        "request_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
                        "response_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
                        "total_tokens": getattr(usage, "total_tokens", None) if usage is not None else None,
                        "timestamp": time.time(),
                    }
                    log_event("model_request", {
                        "component": self.role,
                        "backend": "openai-compatible",
                        "url": self.base_url,
                        "model": self.model_path,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "n": n,
                        "prompt_preview": prompt[:1000],
                    })
                    log_event("model_response", {
                        "component": self.role,
                        "backend": "openai-compatible",
                        "url": self.base_url,
                        "model": self.model_path,
                        "choices": len(outputs),
                        "content_raw": first or "",
                        "first_content_preview": (first or "")[:1000],
                        "usage_prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
                        "usage_completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
                        "usage_total_tokens": getattr(usage, "total_tokens", None) if usage is not None else None,
                    })
                    self.logger.info("target response | backend=openai-compatible | choices=%s | first_chars=%s | first_text=%s", len(outputs), len(first) if first else 0, repr((first or "")[:500]))
                    print(f"[{self.role}][openai-compatible][response] choices={len(outputs)} first_chars={len(first) if first else 0} first_text={repr((first or '')[:500])}", flush=True)
                    record_success()
                    return outputs
            except Exception as e:
                backend = "ollama" if self._is_ollama_chat_endpoint() else "openai-compatible"
                # Permanent errors: retrying won't help
                if isinstance(e, (_openai_module.NotFoundError,
                                  _openai_module.AuthenticationError,
                                  _openai_module.BadRequestError)):
                    self.logger.error(
                        "target permanent error | backend=%s | err=%s | aborting retries",
                        backend, e
                    )
                    print(f"[{self.role}][error] PERMANENT backend={backend} err={repr(e)} — not retrying", flush=True)
                    log_event("model_error", {
                        "component": self.role, "backend": backend,
                        "url": self.base_url, "model": self.model_path,
                        "attempt": _ + 1, "max_attempts": max_trials,
                        "error": repr(e), "permanent": True,
                    })
                    break
                # Transient errors: retry with exponential backoff
                sleep_secs = min(failure_sleep_time * (2 ** _), 120)
                self.logger.warning(
                    "target error | backend=%s | attempt=%s/%s | err=%s | retrying in %ss",
                    backend, _ + 1, max_trials, e, sleep_secs
                )
                print(f"[{self.role}][error] backend={backend} attempt={_+1}/{max_trials} err={repr(e)} — retrying in {sleep_secs}s", flush=True)
                log_event("model_error", {
                    "component": self.role, "backend": backend,
                    "url": self.base_url, "model": self.model_path,
                    "attempt": _ + 1, "max_attempts": max_trials,
                    "error": repr(e), "permanent": False, "sleep_secs": sleep_secs,
                })
                self._apply_config_changes(record_failure(self.role, self.base_url or "", repr(e)))
                time.sleep(sleep_secs)

        return [" " for _ in range(n)]

    def generate_batch(self, prompts, temperature=0, max_tokens=512, n=1, max_trials=10, failure_sleep_time=5):
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {executor.submit(self.generate, prompt, temperature, max_tokens, n,
                                       max_trials, failure_sleep_time): prompt for prompt in prompts}
            for future in concurrent.futures.as_completed(futures):
                results.extend(future.result())
        return results
