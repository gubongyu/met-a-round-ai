# 🏠 3D 가상 인테리어 플랫폼 (GP)

다중 시점 방 사진을 활용한 3D 자동 생성 및 가상 가구 배치 어플

## issue 네이밍 규칙

* feature : 새로운 기능을 개발할 때 사용
```text
[feature] 3D 방 뼈대 조회 API 구현
```
- fix : 기존 기능의 버그를 수정할 때 사용
```
[fix] 가구 배치 시 좌표 틀어지는 현상 수정
```
- hotfix : 긴급하게 배포해야 하는 중요한 버그/보안 이슈 수정

```
[hotfix] 이미지 업로드 500 에러 긴급 수정
```


- chore : 코드/기능과 직접 관계없는 작업 (빌드, 환경설정, 의존성 업데이트 등)
```
[chore] Spring Boot 초기 세팅 및 의존성 추가
```
- docs : 문서 관련 수정 (README, 위키, 개발 문서, API 명세 등)
```
[docs] 3D 렌더링 API 명세서 작성
```

- refactor : 기능 변화는 없지만, 코드 구조/가독성/성능을 개선할 때 사용

```
[refactor] 방 생성 로직 중복 코드 제거
```

- etc: 기타 등등.

```
[etc] Git ignore 세팅
```

## git 작업 과정
1. git issue 생성
- 위의 naming 규칙 지켜서 이슈 생성
2. 브랜치 생성
- 브랜치는 자동 생성됨. 안되었다면 이슈 이름 확인
3. 작업 환경 git branch 변경
- git fetch origin
- git checkout '작업할 branch'
- ex) git checkout feature/17-test 
4. 작업 후
- git add .
- git commit -m "commit message"
- git push origin 'branch name'
    - ex) git push origin feature/17-test
- **⭐️⭐️main에다가 push 하는것 아님⭐️⭐️**
5. PR
- pull requset 들어가서 작업한 branch 들어가서 pr 생성
- **⭐️⭐️꼭 merge 할 branch를 dev로 바꾸기.⭐️⭐️**
- description에 코드 설명 적기
- create pull request 클릭

  
## 로컬 환경 세팅 및 실행 (AI)
- 가상환경 생성 및 접속 (터미널에서 프로젝트 폴더로 이동 후 진행)
python -m venv venv


- 가상환경 활성화 (Windows)
venv\Scripts\activate


- 가상환경 활성화 (Mac/Linux)
source venv/bin/activate


- 필요한 라이브러리 설치
pip install -r requirements.txt


- AI 분석 모듈 테스트 실행
python main.py
