
from pathlib import Path
from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

# 1. 같은 폴더의 .env에서 API 키 가져오기
api_key = dotenv_values(
    Path(__file__).with_name(".env")
).get("OPENAI_API_KEY")

if not api_key or api_key == "your_api_key_here":
    raise SystemExit(".env에 실제 OPENAI_API_KEY를 입력해 주세요.")

# 2. OpenAI 연결
client = OpenAI(api_key=api_key)

try:
    # 3. API 키로 조회 가능한 모델 가져오기
    models = sorted(model.id for model in client.models.list().data)
except OpenAIError as error:
    raise SystemExit(f"모델 조회 실패: {error}")

# 4. 임베딩 모델과 나머지 모델 구분
embedding_models = [m for m in models if "embedding" in m.lower()]
other_models = [m for m in models if m not in embedding_models]

print(f"\n[조회된 모델: {len(models)}개]")
for model in other_models:
    print("-", model)

print(f"\n[임베딩 모델: {len(embedding_models)}개]")
for model in embedding_models:
    # 실제 임베딩 API를 호출하여 확인 (소액 과금 가능)
    try:
        client.embeddings.create(model=model, input="test")
        print(f"- {model}: 사용 가능")
    except OpenAIError as error:
        print(f"- {model}: 호출 실패 ({error})")

print("\n※ 일반 모델은 목록 조회만 수행했습니다.")
