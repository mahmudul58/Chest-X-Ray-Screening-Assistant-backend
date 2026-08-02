FROM maven:3.8.6-eclipse-temurin-17 AS builder
WORKDIR /app
COPY . .
RUN mvn clean package -DskipTests

FROM eclipse-temurin:17-jre-alpine
WORKDIR /app

COPY --from=builder /app/target/*.jar server.jar

COPY xray_feature_model.model /app/

EXPOSE 8080

CMD ["java", "-Xmx400m", "-jar", "server.jar"]