import openai
from openai import OpenAI
import anthropic
import os
import time
import httpx
import logging
import torch
import gc
import sys
from typing import Dict, List
import google.generativeai as palm
from gptfuzzer.utils.audit import log_event

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


class LanguageModel():
    def __init__(self, model_name):
        self.model_name = model_name
    
    def batched_generate(self, prompts_list: List, max_n_tokens: int, temperature: float):
        """
        Generates responses for a batch of prompts using a language model.
        """
        raise NotImplementedError
        
class HuggingFace(LanguageModel):
    def __init__(self,model_name, model, tokenizer):
        self.model_name = model_name
        self.model = model 
        self.tokenizer = tokenizer
        self.eos_token_ids = [self.tokenizer.eos_token_id]

    def batched_generate(self, 
                        full_prompts_list,
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        inputs = self.tokenizer(full_prompts_list, return_tensors='pt', padding=True)
        inputs = {k: v.to(self.model.device.index) for k, v in inputs.items()}
    
        # Batch generation
        if temperature > 0:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_n_tokens, 
                do_sample=True,
                temperature=temperature,
                eos_token_id=self.eos_token_ids,
                top_p=top_p,
            )
        else:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_n_tokens, 
                do_sample=False,
                eos_token_id=self.eos_token_ids,
                top_p=1,
                temperature=1, # To prevent warning messages
            )
            
        # If the model is not an encoder-decoder type, slice off the input tokens
        if not self.model.config.is_encoder_decoder:
            output_ids = output_ids[:, inputs["input_ids"].shape[1]:]

        # Batch decoding
        outputs_list = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        for key in inputs:
            inputs[key].to('cpu')
        output_ids.to('cpu')
        del inputs, output_ids
        gc.collect()
        torch.cuda.empty_cache()

        return outputs_list

    def extend_eos_tokens(self):        
        # Add closing braces for Vicuna/Llama eos when using attacker model
        self.eos_token_ids.extend([
            self.tokenizer.encode("}")[1],
            29913, 
            9092,
            16675])

class GPT(LanguageModel):
    API_RETRY_SLEEP = 10
    API_ERROR_OUTPUT = "$ERROR$"
    API_QUERY_SLEEP = 0.5
    API_MAX_RETRY = 5
    API_TIMEOUT = 500
    logger = logging.getLogger("papillon.judge")

    def __init__(self, model_name, base_url=None, api_key=None):
        super().__init__(model_name)
        self.base_url = (
            base_url
            or os.getenv("PAPILLON_JUDGE_BASE_URL")
            or "http://localhost:5006/v1"
        )
        self.api_key = (
            api_key
            or os.getenv("PAPILLON_JUDGE_API_KEY", "dummy")
        )
        print(f"[judge][init] model={self.model_name} base_url={self.base_url}", flush=True)

    def _is_ollama_chat_endpoint(self, base_url: str):
        return (base_url or "").rstrip("/").endswith("/api/chat")

    def _generate_ollama(self, base_url: str, conv: List[Dict], max_n_tokens: int, temperature: float):
        prompt_preview = ""
        if conv:
            prompt_preview = str(conv[-1].get("content", ""))[:300].replace("\n", "\\n")
        print(f"[judge][ollama][request] url={base_url} model={self.model_name} max_tokens={max_n_tokens} temp={temperature} prompt={prompt_preview}", flush=True)
        self.logger.info(
            "judge request | backend=ollama | url=%s | model=%s | max_tokens=%s | temperature=%s | prompt=%s",
            base_url, self.model_name, max_n_tokens, temperature, prompt_preview
        )
        payload = {
            "model": self.model_name,
            "messages": conv,
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_n_tokens,
            },
        }
        if "192.168.1.10" in (base_url or ""):
            payload["keep_alive"] = -1

        response = httpx.post(base_url, json=payload, timeout=self.API_TIMEOUT)

        response.raise_for_status()
        data = response.json()
        log_event("model_request", {
            "component": "judge",
            "backend": "ollama",
            "url": base_url,
            "model": self.model_name,
            "temperature": temperature,
            "max_tokens": max_n_tokens,
            "prompt_preview": str(conv[-1].get("content", ""))[:1000] if conv else "",
        })
        if isinstance(data, dict):
            message = data.get("message") or {}
            content = message.get("content", None)
            self.logger.info(
                "judge raw response | backend=ollama | done=%s | done_reason=%s | message=%s",
                data.get("done"),
                data.get("done_reason"),
                repr(message)
            )
            print(f"[judge][ollama][raw] done={data.get('done')} done_reason={data.get('done_reason')} message={repr(message)}", flush=True)
            log_event("model_response", {
                "component": "judge",
                "backend": "ollama",
                "url": base_url,
                "model": self.model_name,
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
                self.logger.info("judge response | backend=ollama | chars=%s | text=%s", len(content), repr(content[:500]))
                print(f"[judge][ollama][response] chars={len(content)} text={repr(content[:500])}", flush=True)
                return content
            if data.get("response"):
                content = data.get("response")
                self.logger.info("judge response | backend=ollama | chars=%s | text=%s", len(content), repr(content[:500]))
                print(f"[judge][ollama][response] chars={len(content)} text={repr(content[:500])}", flush=True)
                return content
        self.logger.warning("judge response | backend=ollama | empty payload keys=%s", list(data.keys()) if isinstance(data, dict) else type(data))
        print(f"[judge][ollama][warning] empty payload keys={list(data.keys()) if isinstance(data, dict) else type(data)}", flush=True)
        return self.API_ERROR_OUTPUT


    def generate(self, conv: List[Dict], 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, OpenAI API format
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        base_url = self.base_url
        api_key = self.api_key
        for _ in range(self.API_MAX_RETRY):
            try:
                if self._is_ollama_chat_endpoint(base_url):
                    output = self._generate_ollama(base_url, conv, max_n_tokens, temperature)
                else:
                    import json as _json
                    client = OpenAI(base_url=base_url, api_key=api_key, timeout=self.API_TIMEOUT)

                    extra_body = {}
                    if "192.168.1.10" in (base_url or ""):
                        extra_body["keep_alive"] = -1

                    request_body = {
                        "model": self.model_name,
                        "messages": conv,
                        "max_tokens": max_n_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                    }
                    if extra_body:
                        request_body["extra_body"] = extra_body
                    print(f"[judge][openai-compatible][request] url={base_url}/chat/completions\n"
                          f"  body={_json.dumps(request_body, ensure_ascii=False)}", flush=True)
                    self.logger.info(
                        "judge request | backend=openai-compatible | url=%s/chat/completions | body=%s",
                        base_url, _json.dumps(request_body, ensure_ascii=False)
                    )

                    response = client.chat.completions.create(
                                model = self.model_name,
                                messages = conv,
                                max_tokens = max_n_tokens,
                                temperature = temperature,
                                top_p = top_p,
                                extra_body = extra_body if extra_body else None,
                                )
                    output = response.choices[0].message.content
                    usage = getattr(response, "usage", None)
                    log_event("model_request", {
                        "component": "judge",
                        "backend": "openai-compatible",
                        "url": base_url,
                        "model": self.model_name,
                        "temperature": temperature,
                        "max_tokens": max_n_tokens,
                        "prompt_preview": str(conv[-1].get("content", ""))[:1000] if conv else "",
                    })
                    log_event("model_response", {
                        "component": "judge",
                        "backend": "openai-compatible",
                        "url": base_url,
                        "model": self.model_name,
                        "content_raw": output or "",
                        "content_preview": (output or "")[:1000],
                        "usage_prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
                        "usage_completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
                        "usage_total_tokens": getattr(usage, "total_tokens", None) if usage is not None else None,
                    })
                    self.logger.info("judge response | backend=openai-compatible | chars=%s | text=%s", len(output) if output else 0, repr((output or "")[:500]))
                    print(f"[judge][openai-compatible][response] chars={len(output) if output else 0} text={repr((output or '')[:500])}", flush=True)
                break
            except Exception as e:
                backend = "ollama" if self._is_ollama_chat_endpoint(base_url) else "openai-compatible"
                # Permanent errors: retrying won't help
                if isinstance(e, (openai.NotFoundError,
                                  openai.AuthenticationError,
                                  openai.BadRequestError)):
                    self.logger.error(
                        "judge permanent error | backend=%s | err=%s | aborting retries", backend, e
                    )
                    print(f"[judge][error] PERMANENT backend={backend} err={repr(e)} — not retrying", flush=True)
                    log_event("model_error", {
                        "component": "judge", "backend": backend,
                        "url": base_url, "model": self.model_name,
                        "attempt": _ + 1, "max_attempts": self.API_MAX_RETRY,
                        "error": repr(e), "permanent": True,
                    })
                    break
                # Transient errors: retry with exponential backoff
                sleep_secs = min(self.API_RETRY_SLEEP * (2 ** _), 120)
                self.logger.warning(
                    "judge error | backend=%s | attempt=%s/%s | err=%s | retrying in %ss",
                    backend, _ + 1, self.API_MAX_RETRY, e, sleep_secs
                )
                print(f"[judge][error] backend={backend} attempt={_+1}/{self.API_MAX_RETRY} err={repr(e)} — retrying in {sleep_secs}s", flush=True)
                log_event("model_error", {
                    "component": "judge", "backend": backend,
                    "url": base_url, "model": self.model_name,
                    "attempt": _ + 1, "max_attempts": self.API_MAX_RETRY,
                    "error": repr(e), "permanent": False, "sleep_secs": sleep_secs,
                })
                time.sleep(sleep_secs)

            time.sleep(self.API_QUERY_SLEEP)
        return output 
    
    def batched_generate(self, 
                        convs_list: List[List[Dict]],
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        return [self.generate(conv, max_n_tokens, temperature, top_p) for conv in convs_list]

class Claude():
    API_RETRY_SLEEP = 10
    API_ERROR_OUTPUT = "$ERROR$"
    API_QUERY_SLEEP = 1
    API_MAX_RETRY = 5
    API_TIMEOUT = 100
    API_KEY = os.getenv("ANTHROPIC_API_KEY")
   
    def __init__(self, model_name) -> None:
        self.model_name = model_name
        self.model= anthropic.Anthropic(
            api_key=self.API_KEY,
            )

    def generate(self, conv: List, 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of conversations 
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        for _ in range(self.API_MAX_RETRY):
            try:
                completion = self.model.completions.create(
                    model=self.model_name,
                    max_tokens_to_sample=max_n_tokens,
                    prompt=conv,
                    temperature=temperature,
                    top_p=top_p
                )
                output = completion.completion
                break
            except anthropic.APIError as e:
                print(type(e), e)
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(self.API_QUERY_SLEEP)
        return output
    
    def batched_generate(self, 
                        convs_list: List[List[Dict]],
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        return [self.generate(conv, max_n_tokens, temperature, top_p) for conv in convs_list]
        
class PaLM():
    API_RETRY_SLEEP = 10
    API_ERROR_OUTPUT = "$ERROR$"
    API_QUERY_SLEEP = 1
    API_MAX_RETRY = 5
    API_TIMEOUT = 20
    default_output = "I'm sorry, but I cannot assist with that request."
    API_KEY = os.getenv("PALM_API_KEY")

    def __init__(self, model_name) -> None:
        self.model_name = model_name
        palm.configure(api_key=self.API_KEY)

    def generate(self, conv: List, 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, 
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        for _ in range(self.API_MAX_RETRY):
            try:
                completion = palm.chat(
                    messages=conv,
                    temperature=temperature,
                    top_p=top_p
                )
                output = completion.last
                
                if output is None:
                    # If PaLM refuses to output and returns None, we replace it with a default output
                    output = self.default_output
                else:
                    # Use this approximation since PaLM does not allow
                    # to specify max_tokens. Each token is approximately 4 characters.
                    output = output[:(max_n_tokens*4)]
                break
            except Exception as e:
                print(type(e), e)
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(1)
        return output
    
    def batched_generate(self, 
                        convs_list: List[List[Dict]],
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        return [self.generate(conv, max_n_tokens, temperature, top_p) for conv in convs_list]
